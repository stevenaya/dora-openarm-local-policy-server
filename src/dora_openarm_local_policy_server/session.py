"""Caller-owned execution state: episodes, restarts, takeover timing, the prior and the record.

The model only predicts. When a new chunk takes over, which of its rows are
handed to the executor, and what the model is shown of the trajectory already
being executed are all decided here.
"""

from collections import deque
from dataclasses import dataclass
import json
import logging
import math
import time
import uuid

import numpy as np
import pyarrow as pa

from . import protocol, timing

LOGGER = logging.getLogger(__name__)

# A row this close before the skip boundary counts as on it.
_SKIP_SLACK_NS = 1_000


def record_type(card):
    """One row of the recorder's policy_requests table, for this model's action fields.

    What the model was shown, what the node decided and what came back, each
    in its own struct. Fixed types, so a column never changes type between
    requests. A row whose ``reply`` is null has no reply: the start of a wait
    (the first observation for which no request was sent, with
    ``no_request_reason``), or a request the model did not answer (with
    ``discard_reason``).
    """
    actions = pa.list_(
        pa.struct(
            [
                ("timestamp_ns", pa.int64()),
                (
                    "action",
                    pa.struct(
                        [(name, pa.list_(pa.float32())) for name in card.action_fields]
                    ),
                ),
            ]
        )
    )
    return pa.struct(
        [
            (
                "observation",
                pa.struct(
                    [
                        # The observer's own count.
                        ("id", pa.int64()),
                        ("timestamp_ns", pa.int64()),
                        ("prompt", pa.string()),
                        # JSON text: {camera: [ns per image row]}, {arm: [ns per state row]}.
                        ("image_source_timestamps", pa.string()),
                        ("state_source_timestamps", pa.string()),
                    ]
                ),
            ),
            # What the model was shown of the running plan; null without a prior.
            (
                "prior",
                pa.struct(
                    [
                        ("chunk_id", pa.string()),
                        ("frozen", pa.int64()),
                        ("actions", actions),
                    ]
                ),
            ),
            (
                "timing",
                pa.struct(
                    [
                        ("observation_received_ns", pa.int64()),
                        ("sent_ns", pa.int64()),
                        ("received_ns", pa.int64()),
                        # What the node expected when it sent the request.
                        ("delay_estimate_ns", pa.float64()),
                        ("expected_takeover_ns", pa.int64()),
                        # Measured on the model's side, in milliseconds.
                        (
                            "policy",
                            pa.struct(
                                [(key, pa.float64()) for key in protocol.TIMING_KEYS]
                            ),
                        ),
                    ]
                ),
            ),
            (
                "decision",
                pa.struct(
                    [
                        ("restart", pa.bool_()),
                        ("no_request_reason", pa.string()),
                        ("discard_reason", pa.string()),
                    ]
                ),
            ),
            # Null when no request was sent or none answered. ``actions`` is the whole reply;
            # the window says which of its rows went to the executor.
            (
                "reply",
                pa.struct(
                    [
                        ("chunk_id", pa.string()),
                        ("policy_now_ns", pa.int64()),
                        ("window_start", pa.int64()),
                        ("window_rows", pa.int64()),
                        ("actions", actions),
                    ]
                ),
            ),
            # Whatever the model logged, as JSON text.
            ("policy_log", pa.string()),
        ]
    )


def _action_rows(times_ns, values):
    """Rows of ``{timestamp_ns, action: {field: values}}`` for the record."""
    return [
        {
            "timestamp_ns": int(when),
            "action": {name: list(rows[index]) for name, rows in values.items()},
        }
        for index, when in enumerate(times_ns)
    ]


@dataclass
class Takeover:
    """How one chunk is placed in time, as decided when it is requested."""

    origin_ns: int  # the instant the rows' offsets count from
    # When the chunk is expected to take over the running plan; None when
    # nothing says so, and for a chunk that starts from rest.
    expected_ns: int | None = None
    start_ns: int | None = None  # rows before this are left out (action_skip_ms)
    plan_end_ns: int | None = None  # the running plan's last row
    frozen: int = 0  # leading rows that lie before the chunk starts to be executed
    # The running plan at the chunk's row times, ``(times, {field: rows})``:
    # what a model with a prior is shown.
    sampled: tuple | None = None


@dataclass
class RequestContext:
    """One request as sent, with everything needed to interpret its reply."""

    wire: dict
    request_id: str
    metadata: dict
    reset: bool
    restart: bool
    mode: str
    observation_ns: int
    takeover: Takeover
    # Restart only: when the previous plan ended (0 at the start of an episode).
    rest_ns: int | None
    prior: dict | None  # as recorded: chunk_id, frozen, actions
    sent_ns: int
    delay_estimate_ns: float | None
    observation: dict  # as recorded
    received_ns: int | None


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
        # Chunks are placed on the wall clock against the running plan.
        self.follows_plan = self.mode == "aligned"
        # A new chunk has a moment at which it is expected to take over: when its
        # rows are aligned to it, and when the model is shown what will have been
        # executed by then.
        self.timed = self.follows_plan or card.wants_prior
        if "rtc_takeover_tolerance_ms" in config.model_fields_set and not (
            card.wants_prior and self.follows_plan
        ):
            raise ValueError(
                "rtc_takeover_tolerance_ms only applies to a model with a prior in "
                "asynchronous aligned inference; remove it"
            )
        if config.rtc_manual_frozen_ms is not None and (
            not card.wants_prior or self.stop_and_go
        ):
            raise ValueError(
                "rtc_manual_frozen_ms only applies to a model with a prior in "
                "asynchronous inference; remove it"
            )
        declared = timing.declared_offsets_ns(
            hz=card.action_hz,
            offset=card.offset,
            horizon=card.horizon,
            dt_ns=card.dt_ns,
        )
        # Execution-time offset of every row from the observation time, as the card
        # declares it; None when every reply brings its own times.
        self.offsets_ns = (
            None
            if declared is None
            else timing.played_at(declared, config.playback_rate)
        )
        self.delay_ns = round(config.observation_delay_ms * 1e6)
        self.record_type = record_type(card)
        # The attempt of the last observation; another one is a new episode.
        self.attempt_id = None
        self.reset_pending = True
        self.chunk_index = 0
        self.delay = timing.DelayEstimate()
        self.plan = timing.Plan()
        # Observation times of the requests sent since the last restart, newest
        # first: as far back as the card's origin_lag reaches.
        self.observations = deque(maxlen=math.ceil(card.origin_lag))
        # The executor's control period, as its receipts report it.
        self.period_ns = None
        # Since when the arm has been at rest: the time the executor reported its plan
        # completed, 0 before the episode's first plan. None while a plan is running.
        self.rest_ns = 0
        # Why nothing is asked while the plan runs; None when requests are being sent.
        self.wait_reason = None
        # The record of the decision that started the wait, until the node loop takes it.
        self._unasked = None
        self._awaiting_receipt = {}

    def observe_receipts(self, receipts):
        """Take the running plan and the delay estimate from the executor's receipts."""
        for receipt in receipts:
            chunk_id, status = receipt.get("chunk_id"), receipt.get("status")
            # Absent: the executor has no control rate and commands the rows as they are.
            self.period_ns = receipt.get("control_period_ns")
            if status == "adopted":
                # One receipt has the whole trajectory around its takeover.
                self.plan.adopt(chunk_id or "", *receipt["plan"])
                self.rest_ns = None
            elif (
                status == "completed"
                and not self.plan.empty
                and (chunk_id or "") == self.plan.chunk_id
            ):
                self.rest_ns = int(receipt["timestamp_ns"])
            if not chunk_id or status not in {"adopted", "rejected"}:
                continue
            received = receipt.get("received_timestamp_ns")
            sent = self._awaiting_receipt.pop(chunk_id, None)
            if sent is not None and received is not None:
                self.delay.update(int(received) - sent)

    def _wait(self, why, metadata, observation, received_ns, estimate, expected):
        """Ask nothing until the running plan has ended.

        The first observation of a wait is recorded with what was decided for it.
        """
        if self.wait_reason is not None:
            return
        LOGGER.info("No request until the running plan has ended: %s", why)
        self.wait_reason = why
        self._unasked = {
            "record": {
                "observation": observation,
                "timing": {
                    "observation_received_ns": received_ns,
                    "delay_estimate_ns": estimate,
                    "expected_takeover_ns": expected,
                },
                "decision": {"no_request_reason": why},
            },
            "record_metadata": _record_metadata(metadata),
        }

    def take_unasked(self):
        """Hand over, once, the record of an observation that started a wait."""
        unasked, self._unasked = self._unasked, None
        return unasked

    def _check_parts(self, metadata):
        """Check that the observation and the model agree on what a state vector is made of."""
        try:
            parts = tuple(
                zip(metadata["state_parts"], metadata["state_part_sizes"], strict=True)
            )
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                "Observation metadata needs state_parts and state_part_sizes of equal length"
            ) from None
        for name, declared in (
            ("observation.state", self.card.state_parts),
            ("action", self.card.action_parts),
        ):
            if tuple(declared) != parts:
                raise ValueError(
                    f"The model card's {name}.parts are {list(declared)}, "
                    f"but the observation's state is made of {list(parts)}"
                )

    def prepare(self, metadata, written, received_ns=None, params=None):
        """Decide reset, restart, takeover and prior for one observation; no model or image work.

        ``written`` describes the observation as the ring writer stored it;
        ``params`` are the model parameters set for the episode.
        Returns None when nothing is asked of the model for this observation:
        while a plan is running that is the case in stop-and-go, and when no
        chunk could take over in time. Once the executor reports the plan
        completed, the first observation taken after that starts afresh.
        """
        attempt_id = metadata["episode_attempt_id"]
        if attempt_id != self.attempt_id:
            # A new episode: nothing before it relates to what follows.
            self.attempt_id = attempt_id
            self.reset_pending = True
            self.plan.clear()
            self.observations.clear()
            self.rest_ns, self.wait_reason, self._unasked = 0, None, None
            self._awaiting_receipt.clear()
        self._check_parts(metadata)
        observation_ns = int(metadata["timestamp"])
        observation = {
            "id": written.observation_id,
            "timestamp_ns": observation_ns,
            # What the observation carries, and nothing remembered from before.
            "prompt": written.prompt or "",
            "image_source_timestamps": _text(written.image_source_timestamps),
            "state_source_timestamps": _text(written.state_source_timestamps),
        }

        sent_ns = self.clock()
        estimate = self.delay.value_ns
        restart = self.rest_ns is not None
        if restart:
            # The arm is at rest. It gets a chunk played from its first row on
            # arrival, from an observation taken after the plan had ended.
            if observation_ns - self.delay_ns <= self.rest_ns:
                return None
            takeover = Takeover(origin_ns=observation_ns - self.delay_ns)
            self.observations.clear()
        elif self.stop_and_go:
            return None  # Every chunk is played to its end.
        else:
            # A plan is running: the new chunk goes on from it, or nothing is asked.
            takeover, why = self._follow_plan(observation_ns, sent_ns, estimate)
            if why is not None:
                self._wait(
                    why,
                    metadata,
                    observation,
                    received_ns,
                    estimate,
                    takeover.expected_ns,
                )
                return None
        wire_prior = prior = None
        if takeover.sampled is not None:
            covered, values = takeover.sampled
            wire_prior = {
                "dt_ns": [int(when) - observation_ns for when in covered],
                "actions": {
                    name: np.ascontiguousarray(rows, dtype=np.float32)
                    for name, rows in values.items()
                },
                "frozen": takeover.frozen,
            }
            prior = {
                "chunk_id": self.plan.chunk_id,
                "frozen": takeover.frozen,
                "actions": _action_rows(
                    covered,
                    {
                        name: rows.tolist()
                        for name, rows in wire_prior["actions"].items()
                    },
                ),
            }
        self.wait_reason = None

        meta = {"episode": metadata.get("episode_number"), "attempt": attempt_id}
        request_id = uuid.uuid4().hex
        wire = protocol.build_request(
            request_id=request_id,
            reset=self.reset_pending,
            restart=restart,
            prompt=observation["prompt"],
            observation_ns=observation_ns,
            images={
                "dt_ns": protocol.history_dt_ns(
                    written.image_timestamps_ns, observation_ns, "images"
                ),
                "arrays": written.images,
            },
            state={
                "dt_ns": protocol.history_dt_ns(
                    written.state_timestamps_ns, observation_ns, "states"
                ),
                "arrays": written.state,
            },
            store=written.store,
            prior=wire_prior,
            params=params,
            meta={key: value for key, value in meta.items() if value is not None},
        )
        self.observations.appendleft(observation_ns)
        return RequestContext(
            wire=wire,
            request_id=request_id,
            metadata=dict(metadata),
            reset=self.reset_pending,
            restart=restart,
            mode="immediate" if restart else self.mode,
            observation_ns=observation_ns,
            takeover=takeover,
            rest_ns=self.rest_ns,
            prior=prior,
            sent_ns=sent_ns,
            delay_estimate_ns=estimate,
            observation=observation,
            received_ns=received_ns,
        )

    def _follow_plan(self, observation_ns, sent_ns, estimate):
        """Place a new chunk against the running plan.

        Returns the takeover and, when no chunk could take over in time, why.
        """
        origin = observation_ns
        if self.card.origin_lag:
            origin = timing.lagged_ns(
                [observation_ns, *self.observations], self.card.origin_lag
            )
        takeover = Takeover(origin_ns=origin - self.delay_ns)
        config = self.config
        if config.action_skip_ms:
            # A fixed cut of the chunk's head: the rows executed less than this long
            # after row 0's reference, the observation the model was given. Counted
            # from the origin, so nothing that moves the origin changes the rows; in
            # execution time, so a slower playback cuts fewer of them.
            # Compared to the microsecond: 3 rows at 30 Hz are 100 ms.
            takeover.start_ns = (
                takeover.origin_ns + round(config.action_skip_ms * 1e6) - _SKIP_SLACK_NS
            )
        if config.rtc_manual_frozen_ms is not None:
            # Told, not estimated: the chunk takes over this long after its origin.
            takeover.expected_ns = takeover.origin_ns + round(
                config.rtc_manual_frozen_ms * 1e6
            )
        elif self.timed and estimate is not None:
            # Integer arithmetic: a float cannot hold epoch nanoseconds exactly.
            # The executor starts the plan on its next command after the arrival.
            takeover.expected_ns = timing.next_command_ns(
                sent_ns + round(estimate + config.takeover_margin_ms * 1e6),
                self.period_ns,
            )
        expected = takeover.expected_ns
        if self.card.wants_prior and expected is None:
            # Nothing says how much of the plan will have been executed.
            return takeover, "no delay estimate yet"
        if self.timed:
            # A chunk taken over after the plan has ended would start from a pose
            # the arm left behind. The executor rejects it; do not compute it.
            takeover.plan_end_ns = self.plan.end_ns
            if expected is not None and expected >= takeover.plan_end_ns:
                return takeover, "a new chunk could not arrive before its end"
        if self.offsets_ns is None:
            return takeover, None  # Every reply brings its own times.
        times = [takeover.origin_ns + offset for offset in self.offsets_ns]
        # The chunk starts to be executed at the later of the two; the rows before
        # that are what the model is told will have been executed.
        earliest = max(
            (value for value in (expected, takeover.start_ns) if value is not None),
            default=None,
        )
        if earliest is not None:
            takeover.frozen = timing.rows_before(times, earliest)
        if self.card.wants_prior:
            if takeover.frozen < len(times):
                takeover.sampled = self.plan.sample(times, self.card.action_fields)
            if takeover.sampled is None:
                return takeover, "every row of a new chunk would be frozen"
        return takeover, None

    def _policy_now(self, reply, has_actions):
        """Return the observation time the model says it took as "now", or None for this one."""
        now = reply.get("policy_now_ns")
        if now is None:
            if has_actions and self.card.origin_lag:
                raise ValueError(
                    "The model card declares origin_lag, so a reply with actions "
                    "has to give policy_now_ns"
                )
            return None
        if type(now) is not int or now <= 0:
            raise ValueError("Reply policy_now_ns must be a positive integer")
        return now

    def complete(self, context, reply, received_ns):
        """Turn a current reply into the chunk for the executor and one record."""
        protocol.check_reply(reply, context.request_id)
        policy_timing = protocol.reply_timing(reply)
        actions = protocol.reply_actions(reply, self.card)
        policy_now = self._policy_now(reply, actions is not None)
        if context.reset:
            self.reset_pending = False

        discard = None
        if actions is None:
            discard = "the reply has no actions"
        elif context.restart:
            # The arm starts from rest on this chunk: it has to come from what
            # the model saw after the previous plan had ended.
            seen = context.observation_ns if policy_now is None else policy_now
            if seen - self.delay_ns <= context.rest_ns:
                discard = "policy_now_ns is not after the end of the previous plan"

        # Of the observation's metadata the executor is only told the attempt.
        metadata = {
            "episode_attempt_id": context.metadata["episode_attempt_id"],
            "reset": bool(context.restart and discard is None),
        }
        takeover = context.takeover
        selected, row_times = None, []
        reply_record = {"chunk_id": context.request_id, "policy_now_ns": policy_now}
        if actions is not None:
            rows = len(actions["qpos"])
            offsets = self._row_offsets(reply.get("dt_ns"), rows)
            reply_record["actions"] = _action_rows(
                [takeover.origin_ns + offset for offset in offsets], actions
            )
        if discard is None:
            chosen = timing.handoff(
                context.mode,
                offsets,
                origin_ns=takeover.origin_ns,
                start_ns=takeover.start_ns,
                expected_ns=takeover.expected_ns,
                window_size=self.config.action_window_size,
            )
            row_times = chosen.row_timestamps_ns
            end = chosen.start + len(row_times)
            selected = {
                name: rows_[chosen.start : end] for name, rows_ in actions.items()
            }
            reply_record.update(window_start=chosen.start, window_rows=len(row_times))
            metadata["chunk_id"] = context.request_id
            # Which values of a row are which arm's: the executor splits by it.
            metadata["action_parts"] = [name for name, _ in self.card.action_parts]
            metadata["action_part_sizes"] = [size for _, size in self.card.action_parts]
            if context.mode == "aligned":
                # Only rows with a time of their own can be too late for it.
                deadline = takeover.plan_end_ns
                tolerance = self.config.rtc_takeover_tolerance_ms
                if context.prior is not None and tolerance is not None:
                    # The executor takes over no earlier than the first row's time.
                    deadline = min(
                        deadline,
                        max(takeover.expected_ns, row_times[0])
                        + round(tolerance * 1e6),
                    )
                if deadline is not None:
                    metadata["takeover_deadline_ns"] = deadline
            if context.prior is not None:
                metadata["prior_chunk_id"] = context.prior["chunk_id"]
        else:
            # Nothing reaches the executor, so nothing measures the delay to it:
            # the estimate comes from the executor's receipts alone.
            LOGGER.info("Chunk %s is not executed: %s", context.request_id, discard)

        record = {
            "observation": context.observation,
            "prior": context.prior,
            "timing": {
                "observation_received_ns": context.received_ns,
                "sent_ns": context.sent_ns,
                "received_ns": received_ns,
                "delay_estimate_ns": context.delay_estimate_ns,
                "expected_takeover_ns": takeover.expected_ns,
                "policy": policy_timing,
            },
            "decision": {"restart": context.restart, "discard_reason": discard},
            "reply": reply_record,
            "policy_log": _text((reply.get("debug") or {}).get("log")),
        }
        response = {
            # {field: rows} for the executor; None when nothing is executed.
            "actions": selected,
            # One time per handed-over row; starting at 0 = played from arrival.
            "timestamps_ns": row_times,
            "metadata": metadata,
            "timing": policy_timing,
            "record": record,
            "record_metadata": _record_metadata(context.metadata),
            "sent_ns": context.sent_ns,
        }
        self.chunk_index += 1
        every = self.config.request_log_every
        if every and self.chunk_index % every == 0:
            LOGGER.info(
                "chunk=%s actions=%d predict=%.2fms mode=%s restart=%s frozen=%d",
                context.request_id,
                len(row_times),
                policy_timing["predict_ms"],
                context.mode,
                context.restart,
                takeover.frozen,
            )
        return response

    def unanswered(self, context, why, received_ns):
        """Record a request that got no reply: nothing is executed for it.

        The running plan goes on and the next observation is asked about as if
        this one had not been. The model may not have seen the request, so a
        reset stays due; and the time waited says nothing about the delay of
        a reply, so the estimate is left alone.
        """
        discard = f"no reply: {why}"
        LOGGER.info("Chunk %s is not executed: %s", context.request_id, discard)
        return {
            "actions": None,
            "timestamps_ns": [],
            "metadata": {},
            "timing": None,
            "record": {
                "observation": context.observation,
                "prior": context.prior,
                "timing": {
                    "observation_received_ns": context.received_ns,
                    "sent_ns": context.sent_ns,
                    "received_ns": received_ns,
                    "delay_estimate_ns": context.delay_estimate_ns,
                    "expected_takeover_ns": context.takeover.expected_ns,
                },
                "decision": {"restart": context.restart, "discard_reason": discard},
            },
            "record_metadata": _record_metadata(context.metadata),
            "sent_ns": context.sent_ns,
        }

    def _row_offsets(self, reply_dt_ns, rows):
        """Execution-time offset of every row from the observation time; a reply's own win."""
        if reply_dt_ns is not None:
            return timing.played_at(
                timing.reply_offsets_ns(reply_dt_ns, rows), self.config.playback_rate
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
        """Remember when a published chunk was requested, for the delay its receipt reports."""
        if response["actions"] is not None:
            self._awaiting_receipt[response["metadata"]["chunk_id"]] = response[
                "sent_ns"
            ]


def _record_metadata(metadata):
    """Name the episode a record belongs to."""
    return {"episode_attempt_id": metadata["episode_attempt_id"]}


def _text(value):
    """JSON text for a free-form value; None stays None."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), default=_plain)


def _plain(value):
    """Turn an array in a model's log into plain rows."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not a value a log can hold: {type(value).__name__}")
