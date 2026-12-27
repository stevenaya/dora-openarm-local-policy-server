"""Observations are packed once into ring slots and described for the wire."""

import numpy as np
import pyarrow as pa
import pytest

from conftest import MS, make_observation
from dora_openarm_local_policy_server.fake_model import FakeModel
from dora_openarm_local_policy_server.shm_ring import (
    SharedMemoryRingWriter,
    ShmRingCapacityError,
)

T0 = 1_700_000_000_000_000_000
STORE_KEYS = {
    "path",
    "ring_size",
    "slot_count",
    "slot_size",
    "slot",
    "sequence",
    "payload_size",
}


def pixels(rows, seed=0):
    """Distinct uint8 images ``[rows, 2, 3, 3]``."""
    return (np.arange(rows * 18, dtype=np.uint8) + seed).reshape(rows, 2, 3, 3)


def observation(**how):
    """Two image rows of two cameras beside three state rows."""
    return make_observation(
        T0,
        image_dt_ns=(-100 * MS, 0),
        state_dt_ns=(-20 * MS, -10 * MS, 0),
        cameras={
            "camera_ceiling": pixels(2),
            "camera_wrist_right": pixels(2, seed=100),
        },
        prompt="pick up the cup",
        observation_id=7,
        **how,
    )


def read(written, arrays, name):
    """Read one array back the way a model does: from the store and its description alone."""
    reader = FakeModel()
    try:
        return reader._array(written.store, arrays[name])
    finally:
        reader.close()


def test_images_and_asked_state_fields_are_described_and_live_slots_protected(tmp_path):
    """Every camera sent and the state fields asked for go in; protected slots are not reused."""
    writer = SharedMemoryRingWriter(tmp_path, slot_count=3)
    try:
        first = writer.write(observation(), ("qpos",))
        second = writer.write(observation(), ("qpos",), {first.resource})
        third = writer.write(
            observation(), ("qpos",), {first.resource, second.resource}
        )
        assert {first.resource[2], second.resource[2], third.resource[2]} == {0, 1, 2}
        with pytest.raises(RuntimeError, match="No free"):
            writer.write(
                observation(),
                ("qpos",),
                {first.resource, second.resource, third.resource},
            )
        assert set(first.store) == STORE_KEYS
        assert (second.store["sequence"], third.store["sequence"]) == (
            first.store["sequence"] + 1,
            first.store["sequence"] + 2,
        )
        assert first.prompt == "pick up the cup" and first.observation_id == 7
        assert list(first.images) == ["camera_ceiling", "camera_wrist_right"]
        # Only the state field the model reads, although the observation has more.
        assert list(first.state) == ["qpos"]
        assert all(
            set(item) == {"dtype", "shape", "offset"}
            for item in [*first.images.values(), *first.state.values()]
        )
        camera = read(first, first.images, "camera_wrist_right")
        assert camera.dtype == np.uint8
        np.testing.assert_array_equal(camera, pixels(2, seed=100))
        qpos = read(first, first.state, "qpos")
        assert qpos.dtype == np.float32 and qpos.shape == (3, 16)
        np.testing.assert_array_equal(qpos[:, 0], [0.5, 1.5, 2.5])
        # Each table has its own rows and times.
        assert first.image_timestamps_ns == [T0 - 100 * MS, T0]
        assert first.state_timestamps_ns == [T0 - 20 * MS, T0 - 10 * MS, T0]
        assert first.image_source_timestamps == {
            "camera_ceiling": [T0 - 105 * MS, T0 - 5 * MS],
            "camera_wrist_right": [T0 - 105 * MS, T0 - 5 * MS],
        }
        assert first.state_source_timestamps["left"] == [
            T0 - 23 * MS,
            T0 - 13 * MS,
            T0 - 3 * MS,
        ]
    finally:
        writer.close()


def test_jpeg_images_are_described_file_by_file_and_may_grow(tmp_path):
    """Each row's file lies where the description says, beside a camera sent as pixels."""
    writer = SharedMemoryRingWriter(tmp_path)
    try:
        for files in ([b"first", b"the second file"], [b"x" * 200_000, b"y" * 300_000]):
            written = writer.write(
                observation(files={"camera_head_left": files}), ("qpos",)
            )
            item = written.images["camera_head_left"]
            assert set(item) == {"encoding", "files"} and item["encoding"] == "jpeg"
            with writer.payload(written.store) as payload:
                assert [
                    bytes(payload[offset : offset + size])
                    for offset, size in item["files"]
                ] == files
            np.testing.assert_array_equal(
                read(written, written.images, "camera_wrist_right"),
                pixels(2, seed=100),
            )
            assert read(written, written.state, "qpos").shape == (3, 16)
    finally:
        writer.close()


def test_several_state_fields_each_add_their_own_bytes(tmp_path):
    """A model that reads more of the state gets each field as its own array."""
    one = SharedMemoryRingWriter(tmp_path)
    two = SharedMemoryRingWriter(tmp_path)
    try:
        small = one.write(observation(), ("qpos",))
        written = two.write(observation(), ("qvel", "qpos"))
        assert list(written.state) == ["qvel", "qpos"]
        # Arrays start on 64-byte boundaries; three rows of 16 float32 are 192 bytes.
        assert written.bytes_written - small.bytes_written == 192
        np.testing.assert_array_equal(
            read(written, written.state, "qvel"), -read(written, written.state, "qpos")
        )
    finally:
        one.close()
        two.close()


def test_an_observation_the_model_cannot_read_is_refused(tmp_path):
    """A missing state field or a camera without its shape stops the node with the reason."""
    writer = SharedMemoryRingWriter(tmp_path)
    try:
        with pytest.raises(ValueError, match=r"state fields \['effort'\]"):
            writer.write(observation(), ("qpos", "effort"))
        value = observation()
        images = value.field("images").flatten()
        flat = pa.StructArray.from_arrays(
            [images.field("timestamp_ns"), images.field("camera_ceiling").storage],
            ["timestamp_ns", "camera_ceiling"],
        )
        names = [field.name for field in value.type]
        shapeless = pa.StructArray.from_arrays(
            [
                pa.ListArray.from_arrays(pa.array([0, 2], type=pa.int32()), flat)
                if name == "images"
                else value.field(name)
                for name in names
            ],
            names,
        )
        with pytest.raises(ValueError, match="arrived without its shape"):
            writer.write(shapeless, ("qpos",))
        assert writer.mapping is None
    finally:
        writer.close()


def test_an_observation_that_outgrows_the_ring_is_refused(tmp_path):
    """The ring is sized by the first observation; a larger one later does not fit."""
    writer = SharedMemoryRingWriter(tmp_path)
    try:
        writer.write(make_observation(T0), ("qpos",))
        big = make_observation(
            T0, cameras={"camera_ceiling": np.zeros((1, 64, 64, 3), dtype=np.uint8)}
        )
        with pytest.raises(ShmRingCapacityError):
            writer.write(big, ("qpos",))
    finally:
        writer.close()
