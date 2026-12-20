"""Settings come from one JSON variable and are checked at startup."""

import json

import pytest

from dora_openarm_local_policy_server import config


def load(**values):
    """Load settings from a JSON variable holding ``values``."""
    return config.load({"POLICY_NODE": json.dumps(values)})


def test_defaults_and_values():
    """Read given values and fill the documented defaults."""
    settings = load(socket="/dev/shm/x.socket", infer_hz=5, takeover_mode="immediate")
    assert settings.socket == "/dev/shm/x.socket" and settings.infer_hz == 5.0
    assert settings.inference_mode == "async" and settings.action_window_size is None
    assert settings.start_timeout_sec == 600 and settings.playback_rate == 1.0
    assert (
        settings.takeover_margin_ms,
        settings.rtc_takeover_tolerance_ms,
        settings.rtc_manual_frozen_ms,
        settings.observation_delay_ms,
    ) == (10, 0, None, 0)
    assert settings.takeover_mode == "immediate"
    assert (settings.request_log_every, settings.transport_log_every) == (1, 20)


@pytest.mark.parametrize(
    "values",
    [
        {},  # the model has to be named
        # By one address, not two.
        {"socket": "s", "url": "http://model:8000"},
        {"url": "model:8000"},
        # Only a request sent over the network is given up on.
        {"socket": "s", "request_timeout_sec": 5.0},
        {"url": "http://model:8000", "request_timeout_sec": 0},
        {"socket": "s", "infer-hz": 10},  # wrong key name
        {"socket": "s", "infer_hz": "fast"},  # wrong type
        {"socket": "s", "infer_hz": "10"},  # a number written as text
        {"socket": "s", "action_skip_ms": -1},
        {"socket": "s", "takeover_mode": "timed"},
        {"socket": "s", "infer_hz": 0},
        {"socket": "s", "inference_mode": "stop-and-go", "action_skip_ms": 100},
        {"socket": "s", "playback_rate": 0},
        {"socket": "s", "rtc_manual_frozen_ms": -1},
        # The prompt comes with every observation; the node keeps none of its own.
        {"socket": "s", "prompt": "pick up the cup"},
        # Names this node no longer reads.
        {"socket": "s", "time_scale": 2.0},
        {"socket": "s", "rtc_max_lateness_ms": 40},
        {"socket": "s", "reset_gap": 5},
    ],
)
def test_invalid_settings_stop_startup(values):
    """Stop at startup on a missing, misspelt, mistyped or out-of-range key."""
    with pytest.raises(SystemExit, match="POLICY_NODE"):
        load(**values)


def test_a_model_reached_by_http():
    """``url`` names the model instead of ``socket``; its requests have a timeout."""
    settings = load(url="https://model.example:8443/policy")
    assert settings.socket is None and settings.request_timeout_sec == 10
    assert (
        load(url="http://model:8000", request_timeout_sec=2.5).request_timeout_sec
        == 2.5
    )


def test_not_an_object():
    """Reject a settings variable that is not a JSON object."""
    with pytest.raises(SystemExit, match="POLICY_NODE"):
        config.load({"POLICY_NODE": "[1, 2]"})
