"""Settings come from arguments, environment or the experiment file, and are checked at startup."""

import os

import pytest
import yaml

from dora_openarm_local_policy_server import main as policy_node


def _clear(monkeypatch):
    """Take settings only from what a start gives, not from the shell or a start before."""
    for name in os.environ:
        if name.startswith("POLICY_") or name in ("OPENARM_CONFIG", "DORA_NODE_CONFIG"):
            monkeypatch.delenv(name)


class Started(Exception):
    """The node got as far as opening its model."""


def start(monkeypatch, tmp_path, args=(), env=None, settings=None):
    """Start the node up to opening its model; return the settings it opens it with."""
    _clear(monkeypatch)
    opened = []

    def open_transport(config, shm_writer):
        opened.append(config)
        raise Started

    monkeypatch.setattr(policy_node, "open_transport", open_transport)
    monkeypatch.setenv("DORA_NODE_CONFIG", "node_id: policy-server\n")
    if settings is not None:
        path = tmp_path / "experiment.yaml"
        path.write_text(yaml.safe_dump({"nodes": {"policy-server": settings}}))
        monkeypatch.setenv("OPENARM_CONFIG", str(path))
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    with pytest.raises(Started):
        policy_node.main(list(args))
    return opened[0]


def test_arguments_then_variables_then_the_experiment_file(monkeypatch, tmp_path):
    """Each setting from the first that has it; a model reached by HTTP has a timeout."""
    config = start(
        monkeypatch,
        tmp_path,
        args=["--infer-hz", "5"],
        env={"POLICY_INFER_HZ": "7", "POLICY_TAKEOVER_MODE": "immediate"},
        settings={"socket": "/dev/shm/x.socket", "infer_hz": 9.0, "playback_rate": 0.5},
    )
    assert (config.socket, config.url) == ("/dev/shm/x.socket", None)
    assert (config.infer_hz, config.takeover_mode) == (5.0, "immediate")
    assert (config.playback_rate, config.start_timeout_sec) == (0.5, 600.0)
    remote = start(
        monkeypatch, tmp_path, args=["--url", "https://model.example:8443/policy"]
    )
    assert remote.socket is None and remote.request_timeout_sec == 10


@pytest.mark.parametrize(
    "settings, message",
    [
        ({}, "exactly one of socket and url"),  # the model has to be named
        ({"socket": "s", "url": "http://model:8000"}, "exactly one of socket and url"),
        ({"url": "model:8000"}, "must start with http"),
        # Only a request sent over the network is given up on.
        ({"socket": "s", "request_timeout_sec": 5.0}, "only applies to url"),
        ({"socket": "s", "token_file": __file__}, "only applies to url"),
        ({"url": "http://model:8000", "token_file": "/no/such"}, "token_file"),
        # Only https has a certificate to check.
        ({"url": "http://model:8000", "ca_file": __file__}, "only applies to an https"),
        ({"url": "https://model:8000", "ca_file": "/no/such.pem"}, "ca_file"),
        ({"socket": "s", "infer-hz": 10}, "infer-hz: unknown setting"),
        ({"socket": "s", "infer_hz": "fast"}, "infer_hz"),
        # Stop-and-go plays every chunk from its first row.
        (
            {"socket": "s", "inference_mode": "stop-and-go", "action_skip_ms": 100},
            "stop-and-go requires action_skip_ms = 0",
        ),
    ],
)
def test_invalid_settings_stop_startup(monkeypatch, tmp_path, settings, message):
    """Stop before the model is opened on a missing, contradictory, unknown or mistyped setting."""
    with pytest.raises(SystemExit, match=message):
        start(monkeypatch, tmp_path, settings=settings)
