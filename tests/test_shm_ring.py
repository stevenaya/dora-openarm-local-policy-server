"""Observations are packed once into ring slots and described for the wire."""

import numpy as np
import pyarrow as pa
import pytest

from dora_openarm_local_policy_server.fake_model import FakeModel
from dora_openarm_local_policy_server.shm_ring import SharedMemoryRingWriter

STORE_KEYS = {
    "path",
    "ring_size",
    "slot_count",
    "slot_size",
    "slot",
    "sequence",
    "payload_size",
}


def policy_observation():
    """Build two history rows of position, one camera, a prompt and ids."""
    position = pa.array([[1.0, 2.0], [3.0, 4.0]], type=pa.list_(pa.float32()))
    camera = pa.array([list(range(18)), list(range(18, 36))], type=pa.list_(pa.uint8()))
    return pa.StructArray.from_arrays(
        [
            position,
            camera,
            pa.array(["old", "pick up the cup"]),
            pa.array([1, 2], type=pa.int64()),
        ],
        names=["position", "camera_wrist_right", "task_prompt", "id"],
    )


def state_observation(include=True):
    """Build five image/qpos rows with an optional seven-row state history."""
    qpos = np.arange(80, dtype=np.float32).reshape(5, 16)
    state = np.arange(112, dtype=np.float32).reshape(7, 16)
    state[-1] = qpos[-1]
    values = [
        pa.array(qpos.tolist(), type=pa.list_(pa.float32())),
        pa.array([[1] * 18] * 5, type=pa.list_(pa.uint8())),
    ]
    names = ["position", "camera_ceiling"]
    metadata = {
        "timestamp": 1000,
        "history_delta_indices": [-24, -18, -12, -6, 0],
        "camera_ceiling.height": 2,
        "camera_ceiling.width": 3,
    }
    if include:
        values.append(
            pa.array(
                [None] * 4 + [state.tolist()], type=pa.list_(pa.list_(pa.float32()))
            )
        )
        names.append("state_history")
        metadata.update(
            state_history_delta_indices=[-6, -5, -4, -3, -2, -1, 0],
            state_history_hz=30.0,
            state_history_timestamps=[400, 500, 600, 700, 800, 900, 1000],
        )
    return pa.StructArray.from_arrays(values, names=names), metadata, state


def read(written, name):
    """Read one array back the way a model does: from the store and field list alone."""
    reader = FakeModel()
    try:
        return reader._array(written.store, written.fields, name)
    finally:
        reader.close()


def test_store_and_fields_describe_dense_arrays_and_protect_live_slots(tmp_path):
    """Ring writes preserve arrays and never reuse protected slots."""
    metadata = {
        "timestamp": 123,
        "camera_wrist_right.height": 2,
        "camera_wrist_right.width": 3,
    }
    observation = policy_observation()
    writer = SharedMemoryRingWriter(tmp_path, slot_count=3)
    try:
        first = writer.write(observation, metadata)
        second = writer.write(observation, metadata, {first.resource})
        third = writer.write(observation, metadata, {first.resource, second.resource})
        assert {first.resource[2], second.resource[2], third.resource[2]} == {0, 1, 2}
        with pytest.raises(RuntimeError, match="No free"):
            writer.write(
                observation, metadata, {first.resource, second.resource, third.resource}
            )
        assert set(first.store) == STORE_KEYS and first.prompt == "pick up the cup"
        assert (second.store["sequence"], third.store["sequence"]) == (
            first.store["sequence"] + 1,
            first.store["sequence"] + 2,
        )
        assert [field["name"] for field in first.fields] == [
            "position",
            "camera_wrist_right",
        ]
        assert all(
            set(field) == {"name", "dtype", "shape", "offset"} for field in first.fields
        )
        np.testing.assert_array_equal(read(first, "position"), [[1.0, 2.0], [3.0, 4.0]])
        camera = read(first, "camera_wrist_right")
        assert camera.shape == (2, 2, 3, 3) and camera.dtype == np.uint8
        np.testing.assert_array_equal(
            camera.reshape(2, -1), [list(range(18)), list(range(18, 36))]
        )
    finally:
        writer.close()


def test_state_history_is_packed_once_beside_the_image_rows(tmp_path):
    """The state matrix adds only its own bytes and keeps the image/qpos row count."""
    legacy, metadata, _ = state_observation(False)
    baseline = SharedMemoryRingWriter(tmp_path)
    old_size = baseline.write(legacy, metadata).bytes_written
    baseline.close()
    arrow, metadata, state = state_observation()
    writer = SharedMemoryRingWriter(tmp_path)
    try:
        written = writer.write(arrow, metadata)
        assert written.bytes_written - old_size == state.nbytes
        shapes = {field["name"]: field["shape"] for field in written.fields}
        assert shapes["state_history"] == [7, 16] and shapes["position"] == [5, 16]
        np.testing.assert_array_equal(read(written, "state_history"), state)
    finally:
        writer.close()


def test_writer_rejects_partial_state_history_metadata(tmp_path):
    """State history needs its offsets, rate and timestamps together."""
    arrow, metadata, _ = state_observation()
    del metadata["state_history_timestamps"]
    writer = SharedMemoryRingWriter(tmp_path)
    try:
        with pytest.raises(ValueError, match="requires offsets, rate, and timestamps"):
            writer.write(arrow, metadata)
        assert writer.mapping is None
    finally:
        writer.close()
