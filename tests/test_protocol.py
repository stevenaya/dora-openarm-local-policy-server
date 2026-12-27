"""Handshake, model card and reply layout."""

import copy

import numpy as np
import pytest

from dora_openarm_local_policy_server import protocol
from dora_openarm_local_policy_server.fake_model import FakeModel


def test_handshake_reads_card_declarations():
    """Read what the model takes in and gives back from the card."""
    shake = protocol.parse_handshake(
        FakeModel(
            prior=True,
            horizon=20,
            origin_lag=1.5,
            fields=("qpos", "torque"),
            state_history_dt_ns=(-100, 0),
        ).handshake()
    )
    card = shake.card
    assert (card.action_hz, card.horizon, card.wants_prior, card.origin_lag) == (
        30.0,
        20,
        True,
        1.5,
    )
    assert card.cameras == () and card.image_history_dt_ns == (0,)
    assert card.state_fields == ("qpos",) and card.state_history_dt_ns == (-100, 0)
    assert card.action_fields == ("qpos", "torque")
    assert card.state_parts == card.action_parts == (("right", 8), ("left", 8))
    assert card.action_width == 16
    assert shake.shm_slot_count == 3 and shake.zero_copy_input is False


HEAD = {
    "source": [1280, 720],
    "crop": [23, 0, 1257, 720],
    "size": [384, 224],
    "interpolation": "area",
    "encoding": "rgb8",
    "jpeg_quality": None,
}


def test_card_says_how_each_cameras_images_are_made():
    """The node passes on, unchanged, how the model wants a camera's images made."""
    jpeg_only = {
        **dict.fromkeys(HEAD),
        "interpolation": "area",
        "encoding": "jpeg",
        "jpeg_quality": 90,
    }
    reply = card_with(
        ("observation", "images"),
        {
            "cameras": ["camera_head_left", "camera_ceiling"],
            "history_dt_ns": [0],
            "prepare": {"camera_head_left": HEAD, "camera_ceiling": jpeg_only},
        },
    )
    card = protocol.parse_handshake(reply).card
    assert card.prepare == {"camera_head_left": HEAD, "camera_ceiling": jpeg_only}
    images = {"cameras": ["camera_head_left"], "history_dt_ns": [0]}
    for item, message in (
        ({**HEAD, "crop": [0, 0, 1281, 720]}, "within the source"),
        ({**HEAD, "interpolation": "cubic"}, "interpolation"),
        ({**HEAD, "size": [384.0, 224]}, "integers"),
        ({**HEAD, "source": None}, "crop needs source"),
        ({**HEAD, "encoding": "png"}, "encoding must be one of"),
        ({**HEAD, "jpeg_quality": 90}, "for jpeg only"),
        ({key: value for key, value in HEAD.items() if key != "source"}, "exactly"),
    ):
        bad = card_with(
            ("observation", "images"), {**images, "prepare": {"camera_head_left": item}}
        )
        with pytest.raises(RuntimeError, match=message):
            protocol.parse_handshake(bad)


def card_with(path, value):
    """Build the stand-in model handshake with one card entry replaced."""
    reply = copy.deepcopy(FakeModel().handshake())
    target = reply["card"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return reply


def test_handshake_rejections():
    """Refuse a wrong protocol, a model that is not ready, and an unusable card."""
    reply = FakeModel().handshake()
    with pytest.raises(RuntimeError, match="protocol 4"):
        protocol.parse_handshake({**reply, "protocol": 4})
    with pytest.raises(RuntimeError, match="protocol None"):
        protocol.parse_handshake(
            {key: value for key, value in reply.items() if key != "protocol"}
        )
    with pytest.raises(RuntimeError, match="warming up"):
        protocol.parse_handshake({"ready": False, "error": "warming up"})
    with pytest.raises(RuntimeError, match="model card"):
        protocol.parse_handshake({**reply, "card": None})
    with pytest.raises(RuntimeError, match="zero_copy_input"):
        protocol.parse_handshake({**reply, "zero_copy_input": "copy"})
    with pytest.raises(RuntimeError, match="action.hz"):
        protocol.parse_handshake(FakeModel(prior=True, reply_dt=True).handshake())
    for path, value, message in (
        # The executor commands the arms from qpos.
        (("action", "fields"), ["torque"], "must include qpos"),
        (("action", "fields"), ["qpos", "qpos"], "distinct names"),
        (("action", "parts"), [], "action.parts"),
        (("action", "origin_lag"), -1.0, "origin_lag"),
        # Evenly spaced rows need their number; a list of times replaces the rate.
        (("action", "horizon"), None, "needs a positive action.horizon"),
        (("action", "dt_ns"), [0, 10], "do not go with it"),
        (("observation", "state", "fields"), [], "must not be empty"),
        (("observation", "state", "history_dt_ns"), [-100], "end at 0"),
        (("observation", "images", "history_dt_ns"), [0, -100, 0], "end at 0"),
        (("observation", "state", "parts"), [{"name": "right"}], "state.parts"),
        (
            ("observation", "images", "prepare"),
            {"camera_ceiling": HEAD},
            "does not read",
        ),
    ):
        with pytest.raises(RuntimeError, match=message):
            protocol.parse_handshake(card_with(path, value))
    # No list of cameras means every camera.
    every = protocol.parse_handshake(
        card_with(("observation", "images", "cameras"), None)
    )
    assert every.card.cameras is None


def test_history_rows_run_oldest_to_newest():
    """Express history rows as offsets that end at zero."""
    assert protocol.history_dt_ns([70, 90, 100], 100, "h") == [-30, -10, 0]
    for bad in ([100, 90], [90, 95], []):
        with pytest.raises(ValueError):
            protocol.history_dt_ns(bad, 100, "h")


def test_reply_checks():
    """Raise the model's error text first, then an identifier mismatch."""
    protocol.check_reply({"id": "a", "actions": None}, "a")
    with pytest.raises(RuntimeError, match="out of memory"):
        protocol.check_reply(
            {"error": "out of memory"}, "a"
        )  # no id: the model's own text
    with pytest.raises(RuntimeError, match="expected 'a'"):
        protocol.check_reply({"id": "b"}, "a")


def test_reply_actions_have_every_declared_field_row_for_row():
    """A reply gives all of the card's action fields, equally long and of the card's width."""
    card = protocol.parse_handshake(
        FakeModel(fields=("qpos", "torque")).handshake()
    ).card
    rows = np.zeros((2, 16), np.float32)
    assert protocol.reply_actions({"actions": None}, card) is None
    actions = protocol.reply_actions({"actions": {"torque": rows, "qpos": rows}}, card)
    assert list(actions) == ["qpos", "torque"]  # in the card's order
    assert actions["qpos"] == [[0.0] * 16] * 2  # plain rows from here on
    for bad in (
        rows,  # a bare array: the field names are missing
        {"qpos": rows},
        {"qpos": rows, "torque": rows, "extra": rows},
        {"qpos": rows, "torque": rows[:1]},
        {"qpos": rows, "torque": np.zeros((2, 14), np.float32)},
        {"qpos": rows[:0], "torque": rows[:0]},
        # Numbers as text-era lists, or in another precision, are not the format.
        {"qpos": rows.tolist(), "torque": rows.tolist()},
        {"qpos": rows, "torque": rows.astype(np.float64)},
    ):
        with pytest.raises(ValueError, match="Reply actions"):
            protocol.reply_actions({"actions": bad}, card)
    # A value that is no number would go on to the executor and the arms.
    for bad in (np.nan, np.inf):
        broken = rows.copy()
        broken[1, 3] = bad
        with pytest.raises(ValueError, match="torque must hold finite values"):
            protocol.reply_actions({"actions": {"qpos": rows, "torque": broken}}, card)


def test_reply_timing_is_the_runtimes_three_numbers():
    """A model's own measurements belong in the log, not beside the runtime's."""
    timing = {"input_read_ms": 1, "predict_ms": 2.5, "total_ms": 4}
    assert protocol.reply_timing({"debug": {"timing": timing}}) == {
        "input_read_ms": 1.0,
        "predict_ms": 2.5,
        "total_ms": 4.0,
    }
    for bad in (
        {},
        {"debug": {"timing": {**timing, "denoise_ms": 1.0}}},
        {"debug": {"timing": {"predict_ms": 2.5}}},
    ):
        with pytest.raises(ValueError, match="debug.timing"):
            protocol.reply_timing(bad)
