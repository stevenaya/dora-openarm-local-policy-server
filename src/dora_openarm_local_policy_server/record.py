"""The row the recorder stores for every request: its Arrow type and how it is filled.

A row says what the model was shown, what the node decided and what came back.
Nothing here decides anything; the session hands in what it decided.
"""

import json

import numpy as np
import pyarrow as pa

from . import protocol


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
                        # When the observer sampled each row, oldest first; the
                        # last is timestamp_ns. The model's dt_ns is the difference.
                        ("image_timestamps_ns", pa.list_(pa.int64())),
                        ("state_timestamps_ns", pa.list_(pa.int64())),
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


def action_rows(times_ns, values):
    """Rows of ``{timestamp_ns, action: {field: values}}``."""
    return [
        {
            "timestamp_ns": int(when),
            "action": {name: list(rows[index]) for name, rows in values.items()},
        }
        for index, when in enumerate(times_ns)
    ]


def metadata(observation_metadata):
    """Name the episode a row belongs to."""
    return {"episode_attempt_id": observation_metadata["episode_attempt_id"]}


def observation(written, observation_ns):
    """Fill the ``observation`` column: what the observation carries, nothing remembered."""
    return {
        "id": written.observation_id,
        "timestamp_ns": observation_ns,
        "prompt": written.prompt or "",
        "image_timestamps_ns": list(written.image_timestamps_ns),
        "state_timestamps_ns": list(written.state_timestamps_ns),
        "image_source_timestamps": text(written.image_source_timestamps),
        "state_source_timestamps": text(written.state_source_timestamps),
    }


def prior(chunk_id, frozen, times_ns, arrays):
    """Fill the ``prior`` column: the running plan as the model was shown it."""
    return {
        "chunk_id": chunk_id,
        "frozen": frozen,
        "actions": action_rows(
            times_ns, {name: rows.tolist() for name, rows in arrays.items()}
        ),
    }


def wait_row(observation_row, received_ns, estimate, expected, why):
    """Return the row of the observation that started a wait: no request was sent for it."""
    return {
        "observation": observation_row,
        "timing": {
            "observation_received_ns": received_ns,
            "delay_estimate_ns": estimate,
            "expected_takeover_ns": expected,
        },
        "decision": {"no_request_reason": why},
    }


def request_row(context, received_ns, discard):
    """Return the row of a request, without what a reply adds to it."""
    return {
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
    }


def text(value):
    """JSON text for a free-form value; None stays None."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), default=_plain)


def _plain(value):
    """Turn an array in a model's log into plain rows."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not a value a log can hold: {type(value).__name__}")
