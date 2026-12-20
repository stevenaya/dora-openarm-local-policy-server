"""Messages as they travel between the node and a model."""

import numpy as np
import pytest

from dora_openarm_local_policy_server import wire


def test_arrays_travel_as_themselves_and_broken_ones_are_refused():
    """An array comes back with its type and shape; one that cannot be read is an error."""
    message = {
        "id": "a",
        "rows": np.arange(6, dtype=np.float32).reshape(2, 3),
        "image": np.arange(12, dtype=np.uint8).reshape(1, 2, 2, 3),
        "none": np.zeros((0, 16), np.float32),
        "nested": [{"dt_ns": [-5, 0]}],
    }
    back = wire.unpack(wire.pack(message))
    assert back["id"] == "a" and back["nested"] == [{"dt_ns": [-5, 0]}]
    for name in ("rows", "image", "none"):
        assert back[name].dtype == message[name].dtype
        np.testing.assert_array_equal(back[name], message[name])
    # Only the two types a model is sent and sends back.
    with pytest.raises(TypeError, match="float32 or uint8"):
        wire.pack({"rows": np.zeros(2, np.float64)})
    for broken in (
        {"dtype": "<f8", "shape": [1], "data": bytes(8)},
        {"dtype": "<f4", "shape": [2], "data": bytes(4)},  # does not fill its shape
        {"dtype": "<f4", "shape": [-1], "data": b""},
    ):
        with pytest.raises(ValueError, match="An array on the wire"):
            wire.arrays({"rows": broken})
