"""Settings come from one JSON variable and are checked at startup."""

import json

import pytest

from dora_openarm_local_policy_server import config


def load(**values):
    """Load settings from a JSON variable holding ``values``."""
    return config.load({"POLICY_NODE": json.dumps(values)})


def test_the_model_is_named_by_a_socket_or_a_url():
    """What is given is kept; a model reached by HTTP has a request timeout."""
    local = load(socket="/dev/shm/x.socket", infer_hz=5, takeover_mode="immediate")
    assert (local.socket, local.url) == ("/dev/shm/x.socket", None)
    assert (local.infer_hz, local.takeover_mode) == (5.0, "immediate")
    remote = load(url="https://model.example:8443/policy")
    assert remote.socket is None and remote.request_timeout_sec == 10
    assert (
        load(url="http://model:8000", request_timeout_sec=2.5).request_timeout_sec
        == 2.5
    )


@pytest.mark.parametrize(
    "values",
    [
        {},  # the model has to be named
        {"socket": "s", "url": "http://model:8000"},  # by one address, not two
        {"url": "model:8000"},
        # Only a request sent over the network is given up on.
        {"socket": "s", "request_timeout_sec": 5.0},
        {"socket": "s", "infer-hz": 10},  # a key the node does not know
        {"socket": "s", "infer_hz": "10"},  # a number written as text
        # Stop-and-go plays every chunk from its first row.
        {"socket": "s", "inference_mode": "stop-and-go", "action_skip_ms": 100},
    ],
)
def test_invalid_settings_stop_startup(values):
    """Stop at startup on a missing, contradictory, unknown or mistyped setting."""
    with pytest.raises(SystemExit, match="POLICY_NODE"):
        load(**values)


def test_a_variable_that_is_no_json_object_stops_startup():
    """Neither a list nor text that is not JSON is a set of settings."""
    for raw in ("[1, 2]", "socket=/dev/shm/x.socket"):
        with pytest.raises(SystemExit, match="POLICY_NODE"):
            config.load({"POLICY_NODE": raw})
