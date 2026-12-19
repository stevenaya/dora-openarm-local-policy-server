"""Shared builders: a tiny Arrow observation and a real shared-memory ring."""

import numpy as np
import pyarrow as pa
import pytest

from dora_openarm_local_policy_server.shm_ring import SharedMemoryRingWriter


def make_observation(rows=1, value=0.5):
    """Arrow observation with ``rows`` history rows of 16 joint positions."""
    positions = [[float(value + row)] * 16 for row in range(rows)]
    return pa.StructArray.from_arrays(
        [
            pa.array(list(range(1, rows + 1))),
            pa.array(positions, type=pa.list_(pa.float32())),
        ],
        names=["id", "position"],
    )


def make_metadata(timestamp, rows=1, **extra):
    """Observer metadata for an observation assembled at ``timestamp``."""
    step = 33_333_333
    return {
        "timestamp": timestamp,
        "history_timestamps": [
            timestamp - (rows - 1 - row) * step for row in range(rows)
        ],
        "episode_number": 3,
        "episode_attempt_id": "attempt",
        **extra,
    }


@pytest.fixture
def ring(tmp_path):
    """Provide a ring writer that is closed after the test."""
    writer = SharedMemoryRingWriter(str(tmp_path))
    yield writer
    writer.close()


def receipt_for(
    chunk_id,
    start_ns,
    positions,
    *,
    step_ns=4_000_000,
    received_ns=None,
):
    """Build the executor's ``adopted`` receipt of ``chunk_id``, as the node reads it."""
    positions = np.asarray(positions, dtype=np.float32)
    return {
        "chunk_id": chunk_id,
        "status": "adopted",
        "timestamp_ns": start_ns,
        "received_timestamp_ns": start_ns if received_ns is None else received_ns,
        "control_period_ns": step_ns,
        "plan": (
            start_ns + step_ns * np.arange(len(positions), dtype=np.int64),
            positions,
        ),
    }


def receipt_message(receipt):
    """Build the Arrow message the executor sends for ``receipt``."""
    fields = {name: pa.array([item]) for name, item in receipt.items() if name != "plan"}
    if "plan" in receipt:
        times, actions = receipt["plan"]
        rows = pa.StructArray.from_arrays(
            [
                pa.array(times, type=pa.int64()),
                pa.array(np.asarray(actions).tolist(), type=pa.list_(pa.float32())),
            ],
            names=["timestamp_ns", "action"],
        )
        fields["plan"] = pa.ListArray.from_arrays(pa.array([0, len(rows)], type=pa.int32()), rows)
    return pa.StructArray.from_arrays(list(fields.values()), names=list(fields))
