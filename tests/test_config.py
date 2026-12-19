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
    assert settings.start_timeout_sec == 600 and settings.time_scale == 1.0
    assert (
        settings.takeover_margin_ms,
        settings.rtc_max_lateness_ms,
        settings.observation_latency_ms,
    ) == (10, 0, 0)
    assert (
        settings.takeover_mode == "immediate" and settings.loop_timing_log_every == 20
    )


@pytest.mark.parametrize(
    "values",
    [
        {},  # socket is required
        {"socket": "s", "infer-hz": 10},  # wrong key name
        {"socket": "s", "infer_hz": "fast"},  # wrong type
        {"socket": "s", "infer_hz": "10"},  # a number written as text
        {"socket": "s", "action_skip_ms": -1},
        {"socket": "s", "takeover_mode": "timed"},
        {"socket": "s", "infer_hz": 0},
        {"socket": "s", "takeover_mode": "later"},
        {"socket": "s", "inference_mode": "stop-and-go", "action_skip_ms": 100},
        {"socket": "s", "time_scale": 0},
    ],
)
def test_invalid_settings_stop_startup(values):
    """Stop at startup on a missing, misspelt, mistyped or out-of-range key."""
    with pytest.raises(SystemExit, match="POLICY_NODE"):
        load(**values)


def test_not_an_object():
    """Reject a settings variable that is not a JSON object."""
    with pytest.raises(SystemExit, match="POLICY_NODE"):
        config.load({"POLICY_NODE": "[1, 2]"})
