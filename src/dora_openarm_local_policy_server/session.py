"""Caller-owned execution state: episodes, restarts and what becomes of every reply.

The model only predicts. This keeps what the node knows from one request to
the next (the episode, the executor's plan, the delay estimate) and walks each
observation and each reply through the decisions. How a chunk takes over a
running plan is worked out in ``takeover.py``; the recorder's row is filled in
``record.py``.
"""

from collections import deque
from dataclasses import dataclass
import logging
import math
import time
import uuid

import numpy as np

from . import protocol, record, timing
from . import takeover as placing
from .takeover import Takeover

LOGGER = logging.getLogger(__name__)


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
        self.record_type = record.record_type(card)
        # The attempt of the last observation; another one is a new episode.
        self.attempt_id = None
        # The attempt before that: the running plan's when the task changes in motion.
        self.previous_attempt_id = None
        # The attempt of the last Start; after another one no plan is running.
        self.start_attempt_id = None
        self.reset_pending = True
        self.chunk_index = 0
        self.delay = timing.DelayEstimate()
        self.plan = timing.Plan()
        # Observation times of the requests sent since the last restart, newest
        # first: as far back as the card's origin_lag reaches.
        self.observations = deque(maxlen=math.ceil(card.origin_lag))
        # The executor's control period, as its receipts report it.
        self.period_ns = None
        # Since when execution has been finished: the time the executor reported its plan
        # completed, 0 before the episode's first plan. None while a plan is running.
        self.rest_ns = 0
        # Why nothing is asked while the plan runs; None when requests are being sent.
        self.wait_reason = None
        # What the start of the wait has to send, until the node loop takes it.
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

        The first observation of a wait is recorded with what was decided for it,
        and stops the plan when it is the previous task's.
        """
        if self.wait_reason is not None:
            return
        LOGGER.info("No request until the running plan has ended: %s", why)
        self.wait_reason = why
        self._unasked = {
            **(self._hold() if why == placing.STOPPED else {"actions": None}),
            "record": record.wait_row(
                observation, received_ns, estimate, expected, why
            ),
            "record_metadata": record.metadata(metadata),
        }

    def take_unasked(self):
        """Hand over, once, what the start of a wait sends: a record, and a chunk to stop the arm."""
        unasked, self._unasked = self._unasked, None
        return unasked

    def _hold(self):
        """Return the chunk that stops the running plan: one row, where the plan has the arm now.

        It ends the previous task's motion, so it goes under that attempt. There
        is none once the plan's time is over.
        """
        sampled = self.plan.sample([self.clock()], self.card.action_fields)
        if sampled is None:
            return {"actions": None}
        return {
            "actions": {name: rows.tolist() for name, rows in sampled[1].items()},
            "timestamps_ns": [0],
            "metadata": {
                "episode_attempt_id": self.previous_attempt_id,
                "reset": True,
                **self._chunk_metadata(uuid.uuid4().hex),
            },
        }

    def _chunk_metadata(self, chunk_id):
        """Name a chunk, and tell the executor which values of its rows are which arm's."""
        return {
            "chunk_id": chunk_id,
            "action_parts": [name for name, _ in self.card.action_parts],
            "action_part_sizes": [size for _, size in self.card.action_parts],
        }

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

    def prepare(
        self,
        metadata,
        written,
        received_ns=None,
        params=None,
        start_attempt_id=None,
    ):
        """Decide reset, restart, takeover and prior for one observation; no model or image work.

        ``written`` describes the observation as the ring writer stored it;
        ``params`` are the model parameters set for the episode, and
        ``start_attempt_id`` is the attempt the last Start named.
        Returns None when nothing is asked of the model for this observation:
        while a plan is running that is the case in stop-and-go, and when no
        chunk could take over in time. Once the executor reports the plan
        completed, the first observation taken after that starts afresh.
        """
        if start_attempt_id != self.start_attempt_id:
            self.start_attempt_id = start_attempt_id
            self.plan.clear()
            self.rest_ns = 0
            self._awaiting_receipt.clear()
        attempt_id = metadata["episode_attempt_id"]
        if attempt_id != self.attempt_id:
            # A new episode: the model forgets what it has seen. The executor does
            # not: without a Start it goes on with the plan it has.
            self.previous_attempt_id, self.attempt_id = self.attempt_id, attempt_id
            self.reset_pending = True
            self.observations.clear()
            self.wait_reason, self._unasked = None, None
        self._check_parts(metadata)
        observation_ns = int(metadata["reference_timestamp_ns"])
        observation = record.observation(written, observation_ns)

        sent_ns = self.clock()
        estimate = self.delay.value_ns
        restart, why = self.rest_ns is not None or self.reset_pending, None
        if self.rest_ns is not None:
            # No plan is running. The arm gets a chunk played from its first row on
            # arrival, from an observation taken after the plan had ended.
            if observation_ns - self.delay_ns <= self.rest_ns:
                return None
            takeover = Takeover(origin_ns=observation_ns - self.delay_ns)
        elif self.reset_pending:
            # The previous task's plan is running. The new chunk replaces it if it
            # comes before the plan ends; otherwise the arm is stopped first.
            takeover, why = placing.replace_plan(
                config=self.config,
                plan=self.plan,
                period_ns=self.period_ns,
                origin_ns=observation_ns - self.delay_ns,
                sent_ns=sent_ns,
                estimate=estimate,
            )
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
        if restart:
            self.observations.clear()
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
            prior = record.prior(
                self.plan.chunk_id, takeover.frozen, covered, wire_prior["actions"]
            )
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
        return placing.follow_plan(
            config=self.config,
            card=self.card,
            timed=self.timed,
            offsets_ns=self.offsets_ns,
            plan=self.plan,
            period_ns=self.period_ns,
            origin_ns=origin - self.delay_ns,
            sent_ns=sent_ns,
            estimate=estimate,
        )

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
        policy_timing = protocol.reply_timing(reply)
        actions = protocol.reply_actions(reply, self.card)
        policy_now = self._policy_now(reply, actions is not None)
        if context.reset:
            self.reset_pending = False

        discard = None
        if actions is None:
            discard = "the reply has no actions"
        elif context.restart and context.rest_ns is not None:
            # No plan was running when this chunk was asked for: it has to come from what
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
            reply_record["actions"] = record.action_rows(
                [takeover.origin_ns + offset for offset in offsets], actions
            )
        if discard is None:
            chosen = placing.handoff(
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
            metadata.update(self._chunk_metadata(context.request_id))
            if context.mode == "aligned" or context.restart:
                deadline = placing.deadline_ns(
                    takeover,
                    row_times[0],
                    with_prior=context.prior is not None,
                    tolerance_ms=self.config.rtc_takeover_tolerance_ms,
                )
                if deadline is not None:
                    metadata["takeover_deadline_ns"] = deadline
            if context.prior is not None:
                metadata["prior_chunk_id"] = context.prior["chunk_id"]
        else:
            # Nothing reaches the executor, so nothing measures the delay to it:
            # the estimate comes from the executor's receipts alone.
            LOGGER.info("Chunk %s is not executed: %s", context.request_id, discard)

        row = record.request_row(context, received_ns, discard)
        row["timing"]["policy"] = policy_timing
        row["reply"] = reply_record
        row["policy_log"] = record.text((reply.get("debug") or {}).get("log"))
        response = {
            # {field: rows} for the executor; None when nothing is executed.
            "actions": selected,
            # One time per handed-over row; starting at 0 = played from arrival.
            "timestamps_ns": row_times,
            "metadata": metadata,
            "timing": policy_timing,
            "record": row,
            "record_metadata": record.metadata(context.metadata),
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
            "record": record.request_row(context, received_ns, discard),
            "record_metadata": record.metadata(context.metadata),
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
