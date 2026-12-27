"""Shared builders: the observer's observation, executor receipts and a real ring."""

import numpy as np
import pyarrow as pa
import pytest

from dora_openarm_local_policy_server.shm_ring import SharedMemoryRingWriter

MS = 1_000_000
PARTS = {"right": 8, "left": 8}


def _table(rows):
    """Wrap ``rows`` as the single entry of a list column."""
    return pa.ListArray.from_arrays(pa.array([0, len(rows)], type=pa.int32()), rows)


def _times(values):
    return pa.array(values, type=pa.int64())


def make_observation(
    timestamp,
    *,
    value=0.5,
    state_dt_ns=(0,),
    image_dt_ns=(0,),
    cameras=None,
    files=None,
    prompt="task",
    observation_id=1,
):
    """One observation as the observer sends it: a row holding an image and a state table.

    State row ``r`` has ``qpos`` = ``value + r`` on all 16 joints and ``qvel``
    its negative. ``cameras`` maps a name to uint8 ``[rows, height, width, 3]``,
    ``files`` a camera sent as JPEG to its file for each row.
    """
    cameras, files = cameras or {}, files or {}
    image_times = [timestamp + dt for dt in image_dt_ns]
    arrays, names = [_times(image_times)], ["timestamp_ns"]
    for name, pixels in cameras.items():
        arrays.append(
            pa.FixedShapeTensorArray.from_numpy_ndarray(np.ascontiguousarray(pixels))
        )
        names.append(name)
    for name, rows in files.items():
        arrays.append(pa.array(rows, type=pa.binary()))
        names.append(name)
    if cameras or files:
        arrays.append(
            pa.StructArray.from_arrays(
                [_times([when - 5 * MS for when in image_times]) for _ in names[1:]],
                names[1:],
            )
        )
        names.append("source_timestamp_ns")
    images = pa.StructArray.from_arrays(arrays, names)

    state_times = [timestamp + dt for dt in state_dt_ns]
    qpos = np.array(
        [[value + row] * 16 for row in range(len(state_times))], dtype=np.float32
    )
    states = pa.StructArray.from_arrays(
        [
            _times(state_times),
            pa.StructArray.from_arrays(
                [
                    pa.array(qpos.tolist(), type=pa.list_(pa.float32())),
                    pa.array((-qpos).tolist(), type=pa.list_(pa.float32())),
                ],
                ["qpos", "qvel"],
            ),
            pa.StructArray.from_arrays(
                [
                    _times([when - 2 * MS for when in state_times]),
                    _times([when - 3 * MS for when in state_times]),
                ],
                list(PARTS),
            ),
        ],
        ["timestamp_ns", "state", "source_timestamp_ns"],
    )
    return pa.StructArray.from_arrays(
        [
            pa.array([observation_id], type=pa.int64()),
            pa.array([prompt], type=pa.string()),
            pa.array([None], type=pa.string()),
            _table(images),
            _table(states),
        ],
        ["id", "task_prompt", "phase_classifier_result", "images", "states"],
    )


def make_metadata(timestamp, **extra):
    """Observer metadata for an observation assembled at ``timestamp``."""
    return {
        "reference_timestamp_ns": timestamp,
        "episode_number": 3,
        "episode_attempt_id": "attempt",
        "state_parts": list(PARTS),
        "state_part_sizes": list(PARTS.values()),
        "image_history_dt_ns": [0],
        "state_history_dt_ns": [0],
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
    more=(),
):
    """Build the executor's ``adopted`` receipt of ``chunk_id``, as the node reads it.

    The plan has ``qpos`` = ``positions`` and every field in ``more`` as its negative.
    """
    positions = np.asarray(positions, dtype=np.float32)
    return {
        "chunk_id": chunk_id,
        "status": "adopted",
        "timestamp_ns": start_ns,
        "received_timestamp_ns": start_ns if received_ns is None else received_ns,
        "control_period_ns": step_ns,
        "plan": (
            start_ns + step_ns * np.arange(len(positions), dtype=np.int64),
            {"qpos": positions, **{name: -positions for name in more}},
        ),
    }


def receipt_message(receipt):
    """Build the Arrow message the executor sends for ``receipt``."""
    fields = {
        name: pa.array([item]) for name, item in receipt.items() if name != "plan"
    }
    if "plan" in receipt:
        times, actions = receipt["plan"]
        rows = pa.StructArray.from_arrays(
            [
                _times(times),
                pa.StructArray.from_arrays(
                    [
                        pa.array(
                            np.asarray(values).tolist(), type=pa.list_(pa.float32())
                        )
                        for values in actions.values()
                    ],
                    list(actions),
                ),
            ],
            names=["timestamp_ns", "action"],
        )
        fields["plan"] = _table(rows)
    return pa.StructArray.from_arrays(list(fields.values()), names=list(fields))


def model_reply(request_id, rows=None, *, width=16, fields=("qpos",), **extra):
    """Build a model reply with ``rows`` zero action rows of every field; None: no actions."""
    return {
        "id": request_id,
        "actions": None
        if rows is None
        else {name: np.zeros((rows, width), np.float32) for name in fields},
        "released": [],
        "debug": {
            "timing": {"input_read_ms": 0.1, "predict_ms": 2.0, "total_ms": 2.5},
            "log": {"steps": 4},
        },
        **extra,
    }
