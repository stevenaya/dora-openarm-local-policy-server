# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Messages as they travel: msgpack, with every array as ``{dtype, shape, data}``.

A message is a map of strings, integers, floats, booleans, nulls, lists and
maps. An array is a map with exactly the keys ``dtype`` (``"<f4"`` or
``"|u1"``), ``shape`` (a list of integers) and ``data`` (its bytes, row-major);
it is packed from a NumPy array and unpacked into one.
"""

import math
from pathlib import Path

import msgpack
import numpy as np

DTYPES = {"<f4": np.dtype("<f4"), "|u1": np.dtype("u1")}
ARRAY_KEYS = frozenset({"dtype", "shape", "data"})
# No message is larger than this: a few seconds of camera history.
MAX_MESSAGE_BYTES = 1 << 30


def _default(value):
    """Pack what msgpack does not know: arrays, NumPy scalars and paths."""
    if isinstance(value, np.ndarray):
        if value.dtype.str not in DTYPES:
            raise TypeError(
                f"An array on the wire is float32 or uint8, not {value.dtype}"
            )
        value = np.ascontiguousarray(value)
        return {
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            # The array's own memory when it has any: packed without a copy of its own.
            "data": value.data.cast("B") if value.size else b"",
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not a value a message can hold: {type(value).__name__}")


def pack(message):
    """Encode one message."""
    return msgpack.packb(message, default=_default)


def _array(item):
    dtype = DTYPES.get(item["dtype"])
    shape, data = item["shape"], item["data"]
    if (
        dtype is None
        or not isinstance(shape, list)
        or any(type(size) is not int or size < 0 for size in shape)
        or not isinstance(data, bytes)
        or len(data) != math.prod(shape) * dtype.itemsize
    ):
        raise ValueError(
            "An array on the wire needs a known dtype and data that fills its shape"
        )
    return np.frombuffer(data, dtype).reshape(shape)


def arrays(value):
    """Return a decoded message with every ``{dtype, shape, data}`` as a read-only array."""
    if isinstance(value, dict):
        if value.keys() == ARRAY_KEYS:
            return _array(value)
        return {key: arrays(item) for key, item in value.items()}
    if isinstance(value, list) and value and isinstance(value[0], (dict, list)):
        return [arrays(item) for item in value]
    return value


def unpack(data):
    """Decode one message, arrays included."""
    return arrays(msgpack.unpackb(data))


class Channel:
    """Messages one after another on a connected socket, each a msgpack value."""

    def __init__(self, sock):
        """Wrap a connected stream socket."""
        self.sock = sock
        self.unpacker = msgpack.Unpacker(max_buffer_size=MAX_MESSAGE_BYTES)

    def send(self, message):
        """Encode and send one message."""
        self.write(pack(message))

    def write(self, data):
        """Send one message that is already encoded."""
        self.sock.sendall(data)

    def receive(self):
        """Return the next message as msgpack decoded it, or None when the peer has closed.

        ``arrays`` turns its arrays into NumPy arrays; that can fail on one
        message without losing the place in the stream.
        """
        while True:
            try:
                return next(self.unpacker)
            except StopIteration:
                pass
            data = self.sock.recv(1 << 16)
            if not data:
                return None
            self.unpacker.feed(data)
