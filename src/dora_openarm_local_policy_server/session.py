"""Caller-owned execution state: resets, takeover timing, the prior, windows and the chunk log.

The model only predicts. When a new chunk takes over, which of its rows are
handed to the executor, and what the model is shown of the trajectory already
being executed are all decided here.
"""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
import uuid

import numpy as np
from openarm_policy_runtime import AsyncChunkLogger

from . import protocol, timing

LOGGER = logging.getLogger(__name__)

CHUNK_LOG_SCHEMA = "openarm_policy_chunk_v2"
# Observer metadata that is recorded in the chunk log but not passed downstream.
_LOG_ONLY_METADATA = ("source_timestamps", "state_history_source_timestamps")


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
        self.model_interval_ns = (
            None if card.action_hz is None else timing.interval_from_hz(card.action_hz)
        )
        self.execution_interval_ns = (
            None
            if self.model_interval_ns is None
            else round(self.model_interval_ns * config.time_scale)
        )
        self.prompt = config.prompt
        self.window_start = config.action_window_start
        self.window_size = config.action_window_size
        self.generation = None
        self.reset_pending = self.first = True
        self.trial_id = self.last_end = self.last_observation_ns = None
        self.last_params = None
        self.last_rows = card.horizon
        self.chunk_index = 0
        self.delay = timing.DelayEstimate()
        self.timeline = timing.Timeline()
        self.last_receipt = None
        self._awaiting_receipt = {}
        self.chunk_log = (
            AsyncChunkLogger(config.chunk_log_path, config.chunk_log_queue_size)
            if config.chunk_log_path
            else None
        )

    def _validate_window(self, start, size):
        if start < 0 or (size is not None and size <= 0):
            raise ValueError("Action window requires start >= 0 and size > 0 (or None)")
        if self.stop_and_go and start != 0:
            raise ValueError("stop-and-go requires action window start = 0")

    def log_handshake(self, handshake):
        """Append the handshake to handshake.jsonl beside the chunk log."""
        if not self.config.chunk_log_path:
            return
        path = Path(self.config.chunk_log_path).expanduser().parent / "handshake.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_ns": self.clock(),
            "socket": self.config.socket,
            "takeover_mode": self.mode,
            "reply": handshake.raw,
        }
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def observe_plans(self, plans):
        """Fold executor plans and receipts into the trajectory and the delay estimate."""
        for plan in plans:
            if not plan:
                continue
            if plan.get("positions") and plan.get("row_timestamps_ns"):
                self.timeline.adopt(plan)
            sample, status = plan.get("sample_chunk_id"), plan.get("execution_status")
            if not sample or status not in {"adopted", "rejected"}:
                continue
            received = plan.get("received_timestamp_ns")
            sent = self._awaiting_receipt.pop(sample, None)
            if sent is not None and received is not None:
                self.delay.update(int(received) - sent)
            self.last_receipt = {
                "chunk_id": sample,
                "executor_received_timestamp_ns": received,
                "adopted": status == "adopted",
            }
            if plan.get("rejection_reason"):
                self.last_receipt["rejection_reason"] = plan["rejection_reason"]

    def prepare(self, generation, metadata, prompt, store, fields):
        """Decide reset, takeover and prior for one observation; no model or image work."""
        if generation != self.generation:
            self.generation = generation
            self.reset_pending = self.first = True
            self.last_end = self.trial_id = self.last_observation_ns = None
            self.last_receipt = None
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
        interval = self.execution_interval_ns
        # A restart shows the model no prior and plays the chunk from its first row on arrival.
        restart = self.first or self.stop_and_go
        restart_reason = (
            "first chunk" if self.first else ("stop-and-go" if restart else None)
        )
        origin, takeover, frozen, prior, based_on, arrival = (
            observation_ns,
            None,
            0,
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
            if self.mode == "timed":
                if estimate is None:
                    restart, restart_reason = True, "no delay estimate yet"
                else:
                    # Integer arithmetic: a float cannot hold epoch nanoseconds exactly.
                    takeover = sent_ns + round(
                        estimate + self.config.rtc_margin_ms * 1e6
                    )
                    arrival = takeover
                    if interval is not None:
                        frozen = timing.frozen_rows(takeover, origin, interval)
            else:
                arrival = sent_ns + round(estimate or 0)
                if self.mode == "immediate":
                    frozen = self.window_start
                elif interval is not None:
                    frozen = timing.frozen_rows(arrival, origin, interval)
        if not restart and self.card.wants_prior:
            horizon = self.last_rows
            if self.timeline.empty or self.timeline.end_ns < arrival:
                restart, restart_reason = (
                    True,
                    "old trajectory ends before the new chunk arrives",
                )
            elif horizon is not None and frozen >= horizon:
                restart, restart_reason = True, "frozen rows cover the horizon"
            else:
                sampled = self.timeline.sample(origin, interval, horizon)
                if sampled is None:
                    restart, restart_reason = (
                        True,
                        "row 0 lies outside the known trajectory",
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
        """Turn a current reply into the chunk for the executor and one log record."""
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
            key: value
            for key, value in context.metadata.items()
            if key not in _LOG_ONLY_METADATA
        }
        metadata.update(
            timestamp=received_ns,
            generated_timestamp_ns=received_ns,
            observation_timestamp_ns=context.observation_ns,
            action_window_start=0,
            action_window_size=0,
            reset=bool(context.restart and rows),
            action_time_scale=self.config.time_scale,
        )
        selected, row_times, model_interval = [], [], self.model_interval_ns
        if rows:
            self.last_rows = self.card.horizon or rows
            reply_dt = reply.get("dt_ns")
            offsets = timing.row_offsets_ns(
                rows,
                reply_dt_ns=reply_dt,
                interval_ns=self.model_interval_ns,
                time_scale=self.config.time_scale,
            )
            if reply_dt is not None and rows > 1:
                model_interval = int(reply_dt[1])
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
            metadata.update(
                chunk_id=context.request_id,
                action_window_start=chosen.start,
                action_window_size=len(selected),
                row_timestamps_ns=row_times,
            )
            if model_interval:
                metadata["interval"] = model_interval
            if reply_dt is None and self.execution_interval_ns is not None:
                metadata["execution_interval_ns"] = self.execution_interval_ns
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

        response = {
            "positions": selected,
            "interval": model_interval,
            "metadata": metadata,
            "timing": dict(debug.get("timing") or {}),
        }
        self.chunk_index += 1
        if self.chunk_log is not None:
            model_log = debug.get("log")
            self.chunk_log.log(
                {
                    **(model_log if isinstance(model_log, dict) else {}),
                    "schema": CHUNK_LOG_SCHEMA,
                    "backend": self.card.name,
                    "chunk_index": self.chunk_index,
                    "chunk_id": context.request_id,
                    "episode_number": metadata.get("episode_number"),
                    "episode_attempt_id": metadata.get("episode_attempt_id"),
                    "observation_timestamp": context.observation_ns,
                    "prompt": self.prompt,
                    "full_positions": full,
                    "selected_positions": selected,
                    "action_window": {
                        "start": metadata["action_window_start"],
                        "size": len(selected),
                    },
                    **response,
                    "model_log": None if isinstance(model_log, dict) else model_log,
                    "reset": context.reset,
                    "reset_reason": context.reset_reason,
                    "restart": context.restart,
                    "restart_reason": context.restart_reason,
                    "params": context.params,
                    "prior": (
                        None
                        if context.prior is None
                        else {"actions": context.prior, "frozen": context.frozen}
                    ),
                    "frozen": context.frozen,
                    "takeover_mode": context.mode,
                    "origin_timestamp_ns": context.origin_ns,
                    "row_timestamps_ns": row_times,
                    "takeover_timestamp_ns": metadata.get("takeover_timestamp_ns"),
                    "sent_timestamp_ns": context.sent_ns,
                    "received_timestamp_ns": received_ns,
                    "generated_timestamp_ns": received_ns,
                    "delay_estimate_ns": context.delay_estimate_ns,
                    "model_interval_ns": model_interval,
                    "history_dt_ns": context.history_dt_ns,
                    "state_history_dt_ns": context.state_history_dt_ns,
                    "source_timestamps": _decode(
                        context.metadata.get("source_timestamps")
                    ),
                    "state_history_source_timestamps": _decode(
                        context.metadata.get("state_history_source_timestamps")
                    ),
                    "previous_receipt": self.last_receipt,
                }
            )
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

    def sent(self, response):
        """Consume the first window only after a nonempty current result was published."""
        if response["positions"]:
            self.first = self.reset_pending = False
            self._awaiting_receipt[response["metadata"]["chunk_id"]] = response[
                "sent_ns"
            ]

    def close(self):
        """Flush the chunk log."""
        if self.chunk_log is not None:
            self.chunk_log.close()


def _decode(value):
    return json.loads(value) if isinstance(value, str) and value else value
