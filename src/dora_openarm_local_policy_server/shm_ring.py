"""Application-owned shared-memory transport for policy observations."""

from dataclasses import dataclass
import mmap
import os
import tempfile

import numpy as np
import pyarrow as pa


SHM_RING_TRANSPORT = "shm_ring_v1"
_ALIGNMENT = 64
# Room a slot has for each JPEG file, whose size changes from one to the next.
# Only the memory written to is taken.
_FILE_ROOM = 8 << 20


class ShmRingCapacityError(RuntimeError):
    """Raised when an observation no longer fits the initialized ring."""


@dataclass(frozen=True)
class ShmWriteResult:
    """One observation copied into a ring slot, described for the wire."""

    store: dict  # where the bytes are: the ring file and this observation's slot
    # {camera: {dtype, shape, offset within the slot}}, or, for JPEG files, one
    # per row, {camera: {encoding, files: [[offset, size], ...]}}
    images: dict
    state: dict  # the same for every state field the model reads
    image_timestamps_ns: list  # the time every image row asks for
    state_timestamps_ns: list  # the time every state row asks for
    # Per-row source times, {camera: [ns, ...]} and {arm: [ns, ...]}.
    image_source_timestamps: dict
    state_source_timestamps: dict
    prompt: str | None
    observation_id: int
    resource: tuple[str, str, int]
    bytes_written: int


def _align(value, alignment=_ALIGNMENT):
    return (int(value) + alignment - 1) // alignment * alignment


def _table(observation, name):
    """Return the rows of one of the observation's two tables as a struct array."""
    rows = observation.field(name).flatten()
    if len(observation) != 1 or len(rows) == 0:
        raise ValueError(f"Observation must be one row with a nonempty {name} table")
    return rows


def _source_times(rows):
    names = {field.name for field in rows.type}
    if "source_timestamp_ns" not in names:
        return {}
    column = rows.field("source_timestamp_ns")
    return {field.name: column.field(field.name).to_pylist() for field in column.type}


def _image(column, name):
    """View one camera column without a copy.

    Pixels are one uint8 array [rows, height, width, 3], JPEG images a list of
    each row's bytes.
    """
    if column.type == pa.binary():
        return [np.frombuffer(row.as_buffer(), dtype=np.uint8) for row in column]
    if not isinstance(column.type, pa.FixedShapeTensorType):
        raise ValueError(
            f"Observation camera {name!r} arrived without its shape: it must be a "
            "fixed-shape tensor column (pyarrow 12 or newer on both nodes)"
        )
    shape = tuple(column.type.shape)
    if column.type.value_type != pa.uint8() or len(shape) != 3 or shape[2] != 3:
        raise ValueError(
            f"Observation camera {name!r} must be uint8 [height, width, 3]"
        )
    values = column.storage.flatten().to_numpy(zero_copy_only=True)
    return values.reshape(len(column), *shape)


def _state_rows(column, name):
    """View one state field as float32 [rows, width] without a copy."""
    if column.type != pa.list_(pa.float32()):
        raise ValueError(
            f"Observation state {name!r} is {column.type}; a model reads list<float32> fields"
        )
    offsets = column.offsets.to_numpy(zero_copy_only=True)
    widths = np.diff(offsets)
    if (
        column.null_count
        or not widths.size
        or widths[0] == 0
        or np.any(widths != widths[0])
    ):
        raise ValueError(
            f"Observation state {name!r} rows must be non-empty and of equal length"
        )
    values = column.values.slice(int(offsets[0]), int(offsets[-1] - offsets[0]))
    return values.to_numpy(zero_copy_only=True).reshape(len(column), int(widths[0]))


def _observation_arrays(observation, state_fields):
    """Read the observer's two tables: every camera sent, and the state fields asked for."""
    images, states = _table(observation, "images"), _table(observation, "states")
    cameras = {
        field.name: _image(images.field(field.name), field.name)
        for field in images.type
        if field.name not in ("timestamp_ns", "source_timestamp_ns")
    }
    state = states.field("state")
    available = {field.name for field in state.type}
    missing = [name for name in state_fields if name not in available]
    if missing:
        raise ValueError(
            f"The model reads the state fields {missing}, which the observation does not "
            f"have; it has {sorted(available)}"
        )
    return (
        cameras,
        {name: _state_rows(state.field(name), name) for name in state_fields},
        images,
        states,
    )


class SharedMemoryRingWriter:
    """Copy Dora-backed Arrow fields into a fixed application-owned mmap ring."""

    def __init__(self, shared_dir, slot_count=3):
        """Create an uninitialized ring that allocates on its first write."""
        if slot_count < 3:
            raise ValueError("Shared-memory policy ring requires at least 3 slots")
        self.shared_dir = shared_dir
        self.slot_count = int(slot_count)
        self.path = None
        self.slot_size = 0
        self.ring_size = 0
        self.mapping = None
        self.next_slot = 0
        self.sequence = 0

    def _initialize(self, payload_size):
        slot_size = _align(max(1, payload_size), mmap.PAGESIZE)
        ring_size = slot_size * self.slot_count
        fp = tempfile.NamedTemporaryFile(
            prefix="policy-observation-",
            suffix=".ring",
            dir=self.shared_dir,
            delete=False,
        )
        try:
            fp.truncate(ring_size)
            fp.flush()
            mapping = mmap.mmap(fp.fileno(), ring_size, access=mmap.ACCESS_WRITE)
        finally:
            fp.close()

        self.path = fp.name
        self.slot_size = slot_size
        self.ring_size = ring_size
        self.mapping = mapping

    def _reserve_slot(self, protected_resources):
        protected_slots = {
            int(resource[2])
            for resource in protected_resources
            if resource
            and len(resource) == 3
            and resource[0] == SHM_RING_TRANSPORT
            and resource[1] == self.path
        }
        for _ in range(self.slot_count):
            slot = self.next_slot
            self.next_slot = (self.next_slot + 1) % self.slot_count
            if slot not in protected_slots:
                return slot
        raise RuntimeError("No free shared-memory policy ring slot")

    def write(self, observation, state_fields, protected_resources=()):
        """Copy one observation into a slot and return its wire description.

        Every camera the observer sent goes in, and of the state the fields in
        ``state_fields``.
        """
        cameras, state, images, states = _observation_arrays(observation, state_fields)
        placed = []  # Each array with its offset in the slot.
        payload_size = 0

        def place(array):
            nonlocal payload_size
            offset = _align(payload_size)
            placed.append((offset, array))
            payload_size = offset + array.nbytes
            return offset

        layout = {}
        file_count = 0
        for name, item in {**cameras, **state}.items():
            if isinstance(item, list):
                file_count += len(item)
                files = [[place(file), file.nbytes] for file in item]
                layout[name] = {"encoding": "jpeg", "files": files}
            else:
                layout[name] = {
                    "dtype": item.dtype.str,
                    "shape": list(item.shape),
                    "offset": place(item),
                }

        if self.mapping is None:
            self._initialize(payload_size + file_count * _FILE_ROOM)
        if payload_size > self.slot_size:
            raise ShmRingCapacityError(
                f"Observation payload grew from slot size {self.slot_size} "
                f"to {payload_size} bytes"
            )

        slot = self._reserve_slot(protected_resources)
        slot_base = slot * self.slot_size
        for offset, source in placed:
            target = np.ndarray(
                source.shape,
                dtype=source.dtype,
                buffer=self.mapping,
                offset=slot_base + offset,
            )
            np.copyto(target, source, casting="no")

        self.sequence += 1
        store = {
            "path": self.path,
            "ring_size": self.ring_size,
            "slot_count": self.slot_count,
            "slot_size": self.slot_size,
            "slot": slot,
            "sequence": self.sequence,
            "payload_size": payload_size,
        }
        return ShmWriteResult(
            store=store,
            images={name: layout[name] for name in cameras},
            state={name: layout[name] for name in state},
            image_timestamps_ns=images.field("timestamp_ns").to_pylist(),
            state_timestamps_ns=states.field("timestamp_ns").to_pylist(),
            image_source_timestamps=_source_times(images),
            state_source_timestamps=_source_times(states),
            prompt=observation.field("task_prompt")[0].as_py(),
            observation_id=observation.field("id")[0].as_py(),
            resource=(SHM_RING_TRANSPORT, self.path, slot),
            bytes_written=payload_size,
        )

    def payload(self, store):
        """Return the bytes of one written slot in place; the ring cannot be closed while they are held."""
        base = store["slot"] * self.slot_size
        return memoryview(self.mapping)[base : base + store["payload_size"]]

    def close(self):
        """Close and unlink the application-owned ring."""
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
        if self.path is not None:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass
            self.path = None
