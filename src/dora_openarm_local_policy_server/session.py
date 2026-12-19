"""Caller-owned execution state: resets, takeover timing, the prior, windows and the record.

The model only predicts. When a new chunk takes over, which of its rows are
handed to the executor, and what the model is shown of the trajectory already
being executed are all decided here.
"""

from dataclasses import dataclass
import json
import logging
import time
import uuid

import numpy as np
import pyarrow as pa

from . import protocol, timing

LOGGER = logging.getLogger(__name__)

_ROWS = pa.list_(pa.list_(pa.float64()))
_TIMES = pa.list_(pa.int64())
# One row of the recorder's policy_requests table: what the model was shown,
# what the node decided, and what came back. Fixed types, so a column never
# changes type between requests. Free-form values are JSON text.
# A row without a chunk_id is the start of a wait: the first observation for
# which no request was sent, with the numbers behind that decision.
RECORD_TYPE = pa.struct(
    [
        ("chunk_id", pa.string()),
        ("sent_timestamp_ns", pa.int64()),
        ("received_timestamp_ns", pa.int64()),
        # What the model was shown.
        ("prompt", pa.string()),
        ("observation_timestamp_ns", pa.int64()),
        # The observer's own count; filled in by the node loop.
        ("observation_id", pa.int64()),
        ("history_dt_ns", _TIMES),
        ("state_history_dt_ns", _TIMES),
        ("source_timestamps", pa.string()),
        ("state_history_source_timestamps", pa.string()),
        ("params", pa.string()),
        ("prior", _ROWS),
        ("frozen", pa.int64()),
        ("reset_reason", pa.string()),
        # What the node decided.
        ("restart_reason", pa.string()),
        ("no_request_reason", pa.string()),
        ("takeover_mode", pa.string()),
        ("expected_takeover_timestamp_ns", pa.int64()),
        ("takeover_deadline_ns", pa.int64()),
        ("delay_estimate_ns", pa.float64()),
        ("based_on_chunk_id", pa.string()),
        # What came back and what was handed to the executor.
        ("actions", _ROWS),
        ("action_timestamps_ns", _TIMES),
        ("window_start", pa.int64()),
        ("window_rows", pa.int64()),
        ("model_log", pa.string()),
        ("timing", pa.string()),
    ]
)
# A row this close before the skip boundary counts as on it.
_SKIP_SLACK_NS = 1_000
# What the executor reads from a chunk; nothing else of the observation
# metadata is passed downstream.
_EXECUTOR_METADATA = ("episode_attempt_id",)


@dataclass
class RequestContext:
    """One request as sent, with everything needed to interpret its reply."""

    wire: dict
    request_id: str
    metadata: dict
    prompt: str
    reset: bool
    reset_reason: str | None
    restart: bool
    restart_reason: str | None
    mode: str
    observation_ns: int
    origin_ns: int
    expected_ns: int | None
    plan_end_ns: int | None
    frozen: int
    prior: list | None
    based_on_chunk_id: str | None
    params: dict
    sent_ns: int
    delay_estimate_ns: float | None
    start_ns: int | None
    window_size: int | None
    history_dt_ns: list
    state_history_dt_ns: list | None


class Session:
    """Execution state for one model connection."""

    def __init__(self, config, card, *, clock=time.time_ns):
        """Fix the takeover mode from the settings and the model card."""
        self.config, self.card, self.clock = config, card, clock
        self.stop_and_go = config.inference_mode == "stop-and-go"
        # Wait for the executor's receipt of every chunk before the next request: the
        # prior is cut from the plan that receipt reports. A restart chunk is always
        # waited for.
        self.gated = card.wants_prior
        self.mode = "immediate" if self.stop_and_go else config.takeover_mode
        # Chunks are timed against the running plan and may be given a prior.
        self.follows_plan = self.mode == "aligned"
        if card.wants_prior and not self.stop_and_go and not self.follows_plan:
            raise ValueError(
                "A model with a prior needs takeover_mode aligned: the prior is cut "
                "for the times at which the rows are executed"
            )
        if "rtc_max_lateness_ms" in config.model_fields_set and not (
            card.wants_prior and self.follows_plan
        ):
            raise ValueError(
                "rtc_max_lateness_ms only applies to a model with a prior in "
                "asynchronous aligned inference; remove it"
            )
        declared = timing.declared_offsets_ns(
            hz=card.action_hz, offset=card.offset, horizon=card.horizon, dt_ns=card.dt_ns
        )
        # Execution-time offset of every row from the observation time, as the card
        # declares it; None when every reply brings its own times.
        self.offsets_ns = (
            None if declared is None else timing.scaled(declared, config.time_scale)
        )
        self.prompt = config.prompt
        self.skip_ms = config.action_skip_ms
        self.window_size = config.action_window_size
        self.generation = None
        self.reset_pending = True
        self.last_end = self.last_observation_ns = None
        self.last_params = None
        self.chunk_index = 0
        self.delay = timing.DelayEstimate()
        self.timeline = timing.Timeline()
        # The executor's control period, as its receipts report it.
        self.period_ns = None
        # Since when the arm has been at rest: the time the executor reported its plan
        # completed, 0 before the episode's first plan. None while a plan is running.
        self.rest_ns = 0
        # Why no chunk could be in time, kept for the restart that follows the wait.
        self.waited_for = None
        # The record of the decision that started the wait, until the node loop takes it.
        self._unasked = None
        self._awaiting_receipt = {}

    def observe_receipts(self, receipts):
        """Fold executor receipts into the trajectory and the delay estimate."""
        for receipt in receipts:
            chunk_id, status = receipt.get("chunk_id"), receipt.get("status")
            self.period_ns = receipt.get("control_period_ns")
            if status == "adopted":
                self.timeline.adopt(
                    chunk_id or "",
                    receipt["plan_timestamps_ns"],
                    receipt["plan_positions"],
                )
                self.rest_ns = None
            elif (
                status == "completed"
                and not self.timeline.empty
                and (chunk_id or "") == self.timeline.chunk_id
            ):
                self.rest_ns = int(receipt["timestamp_ns"])
            if not chunk_id or status not in {"adopted", "rejected"}:
                continue
            received = receipt.get("received_timestamp_ns")
            sent = self._awaiting_receipt.pop(chunk_id, None)
            if sent is not None and received is not None:
                self.delay.update(int(received) - sent)

    def _wait(self, why, metadata, **decided):
        """No chunk can take over the running plan in time: ask nothing until it has ended.

        The first observation of a wait is recorded with what was decided for it.
        """
        if self.waited_for is not None:
            return
        LOGGER.info("No request until the running plan has ended: %s", why)
        self.waited_for = why
        self._unasked = {
            "record": {
                "no_request_reason": why,
                "observation_timestamp_ns": int(metadata["timestamp"]),
                **decided,
            },
            "record_metadata": _record_metadata(metadata),
        }

    def take_unasked(self):
        """Hand over, once, the record of an observation that started a wait."""
        unasked, self._unasked = self._unasked, None
        return unasked

    def prepare(self, generation, metadata, prompt, store, fields):
        """Decide reset, takeover and prior for one observation; no model or image work.

        Returns None when nothing is asked of the model for this observation.
        While a plan is running that is the case in stop-and-go, and when no
        chunk could take over in time. Once the executor reports the plan
        completed, the first observation taken after that starts afresh.
        """
        if generation != self.generation:
            self.generation = generation
            self.reset_pending = True
            self.last_end = self.last_observation_ns = None
            self.timeline.clear()
            self.rest_ns, self.waited_for, self._unasked = 0, None, None
            self._awaiting_receipt.clear()
        prompt = prompt or self.prompt

        # The model is told to reset only for what it cannot see itself: a new episode
        # and a long pause. The prompt is in every request; a change is the model's to judge.
        reason = None
        if self.reset_pending:
            reason = "request"
        elif (
            not self.stop_and_go  # Waiting for execution is intentional in synchronous mode.
            and self.last_end is not None
            and self.config.reset_gap is not None
            and time.monotonic() - self.last_end > self.config.reset_gap
        ):
            reason = "idle"

        observation_ns = int(metadata["timestamp"])
        params = {name: metadata[name] for name in self.card.params if name in metadata}
        if self.last_params is not None and params != self.last_params:
            self.delay.parameters_changed()
        self.last_params = params

        sent_ns = self.clock()
        estimate = self.delay.value_ns
        # A restart shows the model no prior and plays the chunk from its first row on
        # arrival. It is what an arm at rest gets, from an observation taken at rest.
        restart_reason = None
        if self.rest_ns is not None:
            if observation_ns <= self.rest_ns:
                return None  # The arm was still moving in this observation.
            if self.timeline.empty:
                restart_reason = "first chunk"
            elif self.stop_and_go:
                restart_reason = "stop-and-go"
            else:
                restart_reason = "plan ended"
                if self.waited_for is not None:
                    restart_reason += f" (waited: {self.waited_for})"
        elif self.stop_and_go:
            return None  # Every chunk is played to its end.
        elif self.card.wants_prior and estimate is None:
            # The plan is running, but nothing says when a chunk would take over.
            restart_reason = "no delay estimate yet"
        restart = restart_reason is not None
        # ``origin`` is the instant the rows' offsets count from: the observation time,
        # unless the card's lag or observation_latency_ms moves it.
        origin, expected, start_ns, frozen, prior, based_on, times, plan_end = (
            observation_ns,
            None,
            None,
            0,
            None,
            None,
            None,
            None,
        )
        if not restart:
            if self.card.origin_lag and self.last_observation_ns is not None:
                origin -= round(
                    self.card.origin_lag * (observation_ns - self.last_observation_ns)
                )
            origin -= round(self.config.observation_latency_ms * 1e6)
            if self.offsets_ns is not None:
                times = [origin + offset for offset in self.offsets_ns]
            if self.skip_ms:
                # A fixed cut of the chunk's head: the rows executed less than this long
                # after row 0's reference, the observation the model was given. Counted
                # from the origin, so nothing that moves the origin changes the rows; in
                # execution time, so a slower playback cuts fewer of them.
                # Compared to the microsecond: 3 rows at 30 Hz are 100 ms.
                start_ns = origin + round(self.skip_ms * 1e6) - _SKIP_SLACK_NS
            if self.follows_plan and estimate is not None:
                # Integer arithmetic: a float cannot hold epoch nanoseconds exactly.
                # The executor starts the plan on its next command after the arrival.
                expected = timing.next_command_ns(
                    sent_ns + round(estimate + self.config.takeover_margin_ms * 1e6),
                    self.period_ns,
                )
            if self.follows_plan and not self.timeline.empty:
                # A chunk taken over after the plan has ended would start from a pose
                # the arm left behind. The executor rejects it; do not compute it.
                plan_end = self.timeline.end_ns
                if expected is not None and expected >= plan_end:
                    self._wait(
                        "a new chunk could not arrive before its end",
                        metadata,
                        sent_timestamp_ns=sent_ns,
                        delay_estimate_ns=estimate,
                        expected_takeover_timestamp_ns=expected,
                    )
                    return None
            # The chunk starts to be executed at the later of the two; the rows before
            # that are what the model is told to keep.
            earliest = max((value for value in (expected, start_ns) if value is not None), default=None)
            if times is not None and earliest is not None:
                frozen = timing.rows_before(times, earliest)
            if self.card.wants_prior:
                sampled = None if frozen >= len(times) else self.timeline.sample(times)
                if sampled is None:
                    self._wait(
                        "every row of a new chunk would be frozen",
                        metadata,
                        sent_timestamp_ns=sent_ns,
                        delay_estimate_ns=estimate,
                        expected_takeover_timestamp_ns=expected,
                        frozen=frozen,
                    )
                    return None
                prior, based_on = sampled.tolist(), self.timeline.chunk_id
        self.waited_for = None

        timestamps = metadata.get("history_timestamps")
        if not isinstance(timestamps, (list, tuple)):
            raise ValueError("Observation metadata needs history_timestamps as a list")
        history = protocol.history_dt_ns(
            timestamps, observation_ns, "history_timestamps"
        )
        state_history = None
        if metadata.get("state_history_timestamps") is not None:
            state_history = protocol.history_dt_ns(
                metadata["state_history_timestamps"],
                observation_ns,
                "state_history_timestamps",
            )
        meta = {
            "episode": metadata.get("episode_number"),
            "attempt": metadata.get("episode_attempt_id"),
        }
        request_id = uuid.uuid4().hex
        wire = protocol.build_request(
            request_id=request_id,
            reset=reason is not None,
            prompt=prompt,
            observation_ns=observation_ns,
            history=history,
            state_history=state_history,
            store=store,
            fields=fields,
            card=self.card,
            prior=prior,
            frozen=frozen,
            params=params,
            meta={key: value for key, value in meta.items() if value is not None},
        )
        self.last_observation_ns = observation_ns
        return RequestContext(
            wire=wire,
            request_id=request_id,
            metadata=dict(metadata),
            prompt=prompt,
            reset=reason is not None,
            reset_reason=reason,
            restart=restart,
            restart_reason=restart_reason,
            mode="immediate" if restart else self.mode,
            observation_ns=observation_ns,
            origin_ns=origin,
            expected_ns=expected,
            plan_end_ns=plan_end,
            frozen=frozen,
            prior=prior,
            based_on_chunk_id=based_on,
            params=params,
            sent_ns=sent_ns,
            delay_estimate_ns=estimate,
            start_ns=start_ns,
            window_size=self.window_size,
            history_dt_ns=history,
            state_history_dt_ns=state_history,
        )

    def complete(self, context, reply, received_ns):
        """Turn a current reply into the chunk for the executor and one record."""
        protocol.check_reply(reply, context.request_id)
        self.last_end = time.monotonic()
        self.prompt = context.prompt
        if context.reset:
            self.reset_pending = False
        debug = reply.get("debug") or {}
        full = reply.get("actions") or []
        if isinstance(full, np.ndarray):
            full = full.tolist()
        rows = len(full)

        metadata = {
            key: context.metadata[key]
            for key in _EXECUTOR_METADATA
            if context.metadata.get(key) is not None
        }
        metadata["reset"] = bool(context.restart and rows)
        selected, row_times, action_times, window_start = [], [], [], 0
        if rows:
            offsets = self._row_offsets(reply.get("dt_ns"), rows)
            action_times = [context.origin_ns + offset for offset in offsets]
            chosen = timing.handoff(
                context.mode,
                offsets,
                origin_ns=context.origin_ns,
                start_ns=context.start_ns,
                expected_ns=context.expected_ns,
                window_size=context.window_size,
            )
            row_times = chosen.row_timestamps_ns
            selected = full[chosen.start : chosen.start + len(row_times)]
            window_start = chosen.start
            metadata["chunk_id"] = context.request_id
            deadline = context.plan_end_ns
            lateness = self.config.rtc_max_lateness_ms
            if context.prior is not None and lateness is not None:
                # The executor takes over no earlier than the first row's time.
                deadline = min(
                    deadline,
                    max(context.expected_ns, row_times[0]) + round(lateness * 1e6),
                )
            if deadline is not None:
                metadata["takeover_deadline_ns"] = deadline
            if context.based_on_chunk_id is not None:
                metadata["based_on_chunk_id"] = context.based_on_chunk_id
        else:
            # Nothing reaches the executor: fall back to the node's own receive time.
            self.delay.update(received_ns - context.sent_ns)

        model_log = debug.get("log")
        record = {
            "chunk_id": context.request_id,
            "sent_timestamp_ns": context.sent_ns,
            "received_timestamp_ns": received_ns,
            "prompt": context.prompt,
            "observation_timestamp_ns": context.observation_ns,
            "history_dt_ns": context.history_dt_ns,
            "state_history_dt_ns": context.state_history_dt_ns,
            "source_timestamps": _text(context.metadata.get("source_timestamps")),
            "state_history_source_timestamps": _text(
                context.metadata.get("state_history_source_timestamps")
            ),
            "params": _text(context.params),
            "prior": context.prior,
            "frozen": context.frozen,
            "reset_reason": context.reset_reason,
            "restart_reason": context.restart_reason,
            "takeover_mode": context.mode,
            "expected_takeover_timestamp_ns": context.expected_ns,
            "takeover_deadline_ns": metadata.get("takeover_deadline_ns"),
            "delay_estimate_ns": context.delay_estimate_ns,
            "based_on_chunk_id": context.based_on_chunk_id,
            "actions": full,
            "action_timestamps_ns": action_times,
            "window_start": window_start,
            "window_rows": len(selected),
            "model_log": _text(model_log),
            "timing": _text(debug.get("timing") or {}),
        }
        response = {
            "positions": selected,
            # One time per handed-over row; starting at 0 = played from arrival.
            "timestamps_ns": row_times,
            "metadata": metadata,
            "timing": dict(debug.get("timing") or {}),
            "record": record,
            "record_metadata": _record_metadata(context.metadata),
        }
        self.chunk_index += 1
        every = self.config.timing_log_every
        if every and self.chunk_index % every == 0:
            LOGGER.info(
                "chunk=%s actions=%d policy=%.2fms mode=%s frozen=%d",
                context.request_id,
                len(selected),
                response["timing"].get("policy_ms", 0),
                context.mode,
                context.frozen,
            )
        response["sent_ns"] = context.sent_ns
        return response

    def _row_offsets(self, reply_dt_ns, rows):
        """Execution-time offset of every row from the observation time; a reply's own win."""
        if reply_dt_ns is not None:
            return timing.scaled(
                timing.reply_offsets_ns(reply_dt_ns, rows), self.config.time_scale
            )
        if self.offsets_ns is None:
            raise ValueError(
                "No action timing: the model card declares neither action.hz nor "
                "action.dt_ns and the reply has no dt_ns"
            )
        if rows != len(self.offsets_ns):
            raise ValueError(
                f"Reply has {rows} action rows; the model card declares {len(self.offsets_ns)}"
            )
        return self.offsets_ns

    def sent(self, response):
        """Consume the first window only after a nonempty current result was published."""
        if response["positions"]:
            self.reset_pending = False
            self._awaiting_receipt[response["metadata"]["chunk_id"]] = response[
                "sent_ns"
            ]

def _record_metadata(metadata):
    """Name the episode a record belongs to."""
    attempt = metadata.get("episode_attempt_id")
    return {} if attempt is None else {"episode_attempt_id": attempt}


def _text(value):
    """JSON text for a free-form value; text from another node passes through as it is."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"))
