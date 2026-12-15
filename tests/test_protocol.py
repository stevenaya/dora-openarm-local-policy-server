"""Handshake and message layout."""

import pytest

from dora_openarm_local_policy_server import protocol
from dora_openarm_local_policy_server.fake_model import FakeModel


def test_handshake_reads_card_declarations():
    """Read rate, horizon and the prior/timestamp declarations from the card."""
    shake = protocol.parse_handshake(
        FakeModel(prior=True, timestamp=True, horizon=20).handshake()
    )
    card = shake.card
    assert (card.action_hz, card.horizon, card.wants_prior, card.wants_timestamp) == (
        30.0,
        20,
        True,
        True,
    )
    assert (
        shake.shm_slot_count == 3
        and shake.input_mode == "copy"
        and card.origin_lag == 0.0
    )


def test_handshake_rejections():
    """Refuse a wrong protocol, a model that is not ready, and an unusable card."""
    reply = FakeModel().handshake()
    with pytest.raises(RuntimeError, match="protocol 2"):
        protocol.parse_handshake({**reply, "protocol": 2})
    with pytest.raises(RuntimeError, match="protocol None"):
        protocol.parse_handshake(
            {key: value for key, value in reply.items() if key != "protocol"}
        )
    with pytest.raises(RuntimeError, match="warming up"):
        protocol.parse_handshake({"ready": False, "error": "warming up"})
    with pytest.raises(RuntimeError, match="model card"):
        protocol.parse_handshake({**reply, "card": None})
    with pytest.raises(RuntimeError, match="action.hz"):
        protocol.parse_handshake(FakeModel(prior=True, reply_dt=True).handshake())


def test_history_rows_run_oldest_to_newest():
    """Express history rows as offsets that end at zero."""
    assert protocol.history_dt_ns([70, 90, 100], 100, "h") == [-30, -10, 0]
    for bad in ([100, 90], [90, 95], []):
        with pytest.raises(ValueError):
            protocol.history_dt_ns(bad, 100, "h")


def test_reply_checks():
    """Raise the model's error text first, then an identifier mismatch."""
    protocol.check_reply({"id": "a", "actions": []}, "a")
    with pytest.raises(RuntimeError, match="out of memory"):
        protocol.check_reply(
            {"error": "out of memory"}, "a"
        )  # no id: the model's own text
    with pytest.raises(RuntimeError, match="expected 'a'"):
        protocol.check_reply({"id": "b"}, "a")
