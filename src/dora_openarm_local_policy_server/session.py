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
RECORD_TYPE = pa.struct(
    [
        ("chunk_id", pa.string()),
        ("sent_timestamp_ns", pa.int64()),
        ("received_timestamp_ns", pa.int64()),
        # What the model was shown.
        ("prompt", pa.string()),
        ("observation_timestamp_ns", pa.int64()),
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
        ("takeover_mode", pa.string()),
        ("origin_timestamp_ns", pa.int64()),
        ("takeover_timestamp_ns", pa.int64()),
        ("delay_estimate_ns", pa.float64()),
        ("based_on_chunk_id", pa.string()),
        # What came back and what was handed to the executor.
        ("actions", _ROWS),
        ("window_start", pa.int64()),
        ("row_timestamps_ns", _TIMES),
        ("model_log", pa.string()),
        ("timing", pa.string()),
    ]
)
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
    trial: object
    reset: bool
    reset_reason: str | None
    restart: bool
    restart_reason: str | None
    mode: str
    observation_ns: int
    origin_ns: int
    takeover_ns: int | None
    frozen: int
    prior: list | None
    based_on_chunk_id: str | None
    params: dict
    sent_ns: int
    delay_estimate_ns: float | None
    window_start: int
    window_size: int | None
    history_dt_ns: list
    state_history_dt_ns: list | None


class Session:
    """Execution state for one model connection."""

    def __init__(self, config, card, *, clock=time.time_ns):
        """Fix the takeover mode from the settings and the model card."""
        self.config, self.card, self.clock = config, card, clock
        self.stop_and_go = config.inference_mode == "stop-and-go"
        # Wait for the executor's receipt of the previous chunk before the next request.
        self.gated = self.stop_and_go or card.wants_prior
        self.mode = (
            "immediate"
            if self.stop_and_go
            else config.takeover_mode or ("timed" if card.wants_prior else "aligned")
        )
        declared = timing.declared_offsets_ns(
            hz=card.action_hz, offset=card.offset, horizon=card.horizon, dt_ns=card.dt_ns
        )
        # Execution-time offset of every row from the observation time, as the card
        # declares it; None when every reply brings its own times.
        self.offsets_ns = (
            None if declared is None else timing.scaled(declared, config.time_scale)
        )
        if config.rtc_min_frozen_rows and (
            self.mode != "timed" or self.offsets_ns is None
        ):
            raise ValueError(
                "rtc_min_frozen_rows needs timed takeover and a model whose card declares "
                "its action times"
            )
        self.prompt = config.prompt
        self.window_start = config.action_window_start
        self.window_size = config.action_window_size
        self.generation = None
        self.reset_pending = self.first = True
        self.trial_id = self.last_end = self.last_observation_ns = None
        self.last_params = None
        self.chunk_index = 0
        self.delay = timing.DelayEstimate()
        self.timeline = timing.Timeline()
        self._awaiting_receipt = {}

    def _validate_window(self, start, size):
        if start < 0 or (size is not None and size <= 0):
            raise ValueError("Action window requires start >= 0 and size > 0 (or None)")
        if self.stop_and_go and start != 0:
            raise ValueError("stop-and-go requires action window start = 0")

    def observe_receipts(self, receipts):
        """Fold executor receipts into the trajectory and the delay estimate."""
        for receipt in receipts:
            chunk_id, status = receipt.get("chunk_id"), receipt.get("status")
            if status == "adopted":
                self.timeline.adopt(
                    chunk_id or "",
                    receipt["plan_timestamps_ns"],
                    receipt["plan_positions"],
                )
            if not chunk_id or status not in {"adopted", "rejected"}:
                continue
            received = receipt.get("received_timestamp_ns")
            sent = self._awaiting_receipt.pop(chunk_id, None)
            if sent is not None and received is not None:
                self.delay.update(int(received) - sent)

    def prepare(self, generation, metadata, prompt, store, fields):
        """Decide reset, takeover and prior for one observation; no model or image work."""
        if generation != self.generation:
            self.generation = generation
            self.reset_pending = self.first = True
            self.last_end = self.trial_id = self.last_observation_ns = None
            self.timeline.clear()
            self._awaiting_receipt.clear()
        raw_start = metadata.get("action_window_start")
        start = self.window_start if raw_start is None else int(raw_start)
        size = metadata.get("action_window_size", self.window_size)
        size = None if size is None else int(size)
        self._validate_window(start, size)
        self.window_start, self.window_size = start, size
        prompt = prompt or self.prompt
        trial = metadata.get("inference_trial_id", self.trial_id)

        reason = None
        if self.reset_pending:
            reason = "request"
        elif self.trial_id is not None and trial != self.trial_id:
            reason = "trial"
            self.first = True
        elif prompt != self.prompt:
            reason = "prompt"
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
        # A restart shows the model no prior and plays the chunk from its first row on arrival.
        restart = self.first or self.stop_and_go
        restart_reason = (
            "first chunk" if self.first else ("stop-and-go" if restart else None)
        )
        # ``origin`` is the instant the rows' offsets count from: the observation time,
        # unless the card's lag or the bias setting moves it.
        origin, takeover, frozen, prior, based_on, arrival, times = (
            observation_ns,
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
            origin -= round(self.config.rtc_delay_bias_ms * 1e6)
            if self.offsets_ns is not None:
                times = [origin + offset for offset in self.offsets_ns]
            if self.mode == "timed":
                if estimate is None:
                    restart, restart_reason = True, "no delay estimate yet"
                else:
                    # Integer arithmetic: a float cannot hold epoch nanoseconds exactly.
                    takeover = sent_ns + round(
                        estimate + self.config.rtc_margin_ms * 1e6
                    )
                    arrival = takeover
                    if times is not None:
                        frozen = timing.rows_before(times, takeover)
                        floor = self.config.rtc_min_frozen_rows
                        if frozen < floor:
                            # Take over later, exactly on the first row that is not frozen.
                            frozen = floor
                            if floor < len(times):
                                takeover = arrival = times[floor]
            else:
                arrival = sent_ns + round(estimate or 0)
                if self.mode == "immediate":
                    frozen = self.window_start
                elif times is not None:
                    frozen = timing.rows_before(times, arrival)
        if not restart and self.card.wants_prior:
            if self.timeline.empty or self.timeline.end_ns < arrival:
                restart, restart_reason = (
                    True,
                    "old trajectory ends before the new chunk arrives",
                )
            elif frozen >= len(times):
                restart, restart_reason = True, "frozen rows cover the horizon"
            else:
                sampled = self.timeline.sample(times)
                if sampled is None:
                    restart, restart_reason = (
                        True,
                        "row 0 lies after the known trajectory",
                    )
                else:
                    prior, based_on = sampled.tolist(), self.timeline.chunk_id
        if restart:
            origin, takeover, frozen, prior, based_on = (
                observation_ns,
                None,
                0,
                None,
                None,
            )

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
            "trial": trial,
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
            trial=trial,
            reset=reason is not None,
            reset_reason=reason,
            restart=restart,
            restart_reason=restart_reason,
            mode="immediate" if restart else self.mode,
            observation_ns=observation_ns,
            origin_ns=origin,
            takeover_ns=takeover,
            frozen=frozen,
            prior=prior,
            based_on_chunk_id=based_on,
            params=params,
            sent_ns=sent_ns,
            delay_estimate_ns=estimate,
            window_start=0 if restart else self.window_start,
            window_size=self.window_size,
            history_dt_ns=history,
            state_history_dt_ns=state_history,
        )

    def complete(self, context, reply, received_ns):
        """Turn a current reply into the chunk for the executor and one record."""
        protocol.check_reply(reply, context.request_id)
        self.last_end = time.monotonic()
        self.prompt = context.prompt
        self.trial_id = context.trial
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
        selected, row_times, window_start = [], [], 0
        first_row_ns = context.origin_ns
        if rows:
            offsets = self._row_offsets(reply.get("dt_ns"), rows)
            first_row_ns = context.origin_ns + offsets[0]
            chosen = timing.handoff(
                context.mode,
                offsets,
                origin_ns=context.origin_ns,
                takeover_ns=context.takeover_ns,
                window_start=context.window_start,
                window_size=context.window_size,
            )
            row_times = chosen.row_timestamps_ns
            selected = full[chosen.start : chosen.start + len(row_times)]
            window_start = chosen.start
            metadata.update(chunk_id=context.request_id, row_timestamps_ns=row_times)
            if chosen.takeover_timestamp_ns is not None:
                metadata["takeover_timestamp_ns"] = chosen.takeover_timestamp_ns
                metadata["max_lateness_ns"] = round(
                    self.config.rtc_max_lateness_ms * 1e6
                )
            if context.based_on_chunk_id is not None:
                metadata["based_on_chunk_id"] = context.based_on_chunk_id
        else:
            # Nothing reaches the executor: fall back to the node's own receive time.
            self.delay.update(received_ns - context.sent_ns)
        if self.stop_and_go:
            metadata["inference_mode"] = "stop-and-go"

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
            "origin_timestamp_ns": first_row_ns,
            "takeover_timestamp_ns": metadata.get("takeover_timestamp_ns"),
            "delay_estimate_ns": context.delay_estimate_ns,
            "based_on_chunk_id": context.based_on_chunk_id,
            "actions": full,
            "window_start": window_start,
            "row_timestamps_ns": row_times,
            "model_log": _text(model_log),
            "timing": _text(debug.get("timing") or {}),
        }
        response = {
            "positions": selected,
            "metadata": metadata,
            "timing": dict(debug.get("timing") or {}),
            "record": record,
            "record_metadata": {
                key: context.metadata[key]
                for key in ("episode_attempt_id",)
                if context.metadata.get(key) is not None
            },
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
            self.first = self.reset_pending = False
            self._awaiting_receipt[response["metadata"]["chunk_id"]] = response[
                "sent_ns"
            ]

def _text(value):
    """JSON text for a free-form value; text from another node passes through as it is."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"))
