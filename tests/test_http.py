"""The node's loop against a model reached by HTTP: the arrays travel with the request."""

import http.server
import json
import logging
import threading
import time

from conftest import make_metadata, make_observation
from dora_openarm_local_policy_server import main as bridge
from dora_openarm_local_policy_server.config import Config
from dora_openarm_local_policy_server.fake_model import FakeModel
from dora_openarm_local_policy_server.shm_ring import SharedMemoryRingWriter
from dora_openarm_local_policy_server.transport import TOKEN_ENV_VAR, open_transport
from test_node_loop import T0, Node, statuses


class Service(http.server.ThreadingHTTPServer):
    """The stand-in model behind HTTP, as the runtime serves it."""

    daemon_threads = True

    def __init__(self, model, *, token=None, lost=0, lost_for=0.5):
        """``lost``: so many first requests are sat on for ``lost_for`` s, never reaching the model."""
        self.model, self.token = model, token
        self.lost, self.lost_for = lost, lost_for
        self.tokens = []  # the Authorization header of every request
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        """Where the node finds the service."""
        return f"http://127.0.0.1:{self.server_address[1]}/policy"


class Handler(http.server.BaseHTTPRequestHandler):
    """GET: the handshake. POST: a request line, a newline and the arrays."""

    protocol_version = "HTTP/1.1"

    def _send(self, status, reply):
        body = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _refused(self):
        given = self.headers.get("Authorization")
        self.server.tokens.append(given)
        if self.server.token is None or given == f"Bearer {self.server.token}":
            return False
        self._send(401, {"error": "missing or wrong access token"})
        return True

    def do_GET(self):  # noqa: D102
        if not self._refused():
            self._send(200, self.server.model.handshake())

    def do_POST(self):  # noqa: D102
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self._refused():
            return
        if self.server.lost:
            self.server.lost -= 1
            time.sleep(self.server.lost_for)
            self.close_connection = True
            return
        line, _, payload = body.partition(b"\n")
        self._send(200, self.server.model.infer(json.loads(line), payload))

    def log_message(self, *args):  # noqa: D102
        pass


def run(monkeypatch, tmp_path, service, node=None, environ=None, **settings):
    """Run the node's loop against ``service``."""
    node = node or Node()
    monkeypatch.setattr(bridge.dora, "Node", lambda: node)
    writer = SharedMemoryRingWriter(str(tmp_path))
    settings = {"transport_log_every": 0, "start_timeout_sec": 5, **settings}
    config = Config(url=service.url, **settings)
    transport = open_transport(config, writer, environ or {})
    error = None
    try:
        bridge._main_dora(transport, config=config, shm_writer=writer)
    except Exception as exc:
        error = exc
    finally:
        transport.close()
        writer.close()  # fails if the transport still held the ring's bytes
        service.shutdown()
        service.server_close()
    return node, error


def test_the_arrays_travel_with_the_request(monkeypatch, tmp_path):
    """The model reads the state from the bytes after the request line, not from a ring."""
    model = FakeModel(horizon=3, state_history_dt_ns=(-50_000_000, 0))
    node, error = run(
        monkeypatch,
        tmp_path,
        Service(model),
        node=Node(make_observation(T0, value=0.25, state_dt_ns=(-50_000_000, 0))),
    )
    assert error is None and [status for status, _ in statuses(node)] == [
        "loading",
        "ready",
    ]
    (request,) = model.requests
    # No ring is named: 2 rows of 16 float32 follow the line.
    assert request["obs"]["store"] == {"payload_size": 128}
    assert request["obs"]["state"]["arrays"] == [
        {"name": "qpos", "dtype": "<f4", "shape": [2, 16], "offset": 0}
    ]
    (actions,) = [values for name, values, _ in node.outputs if name == "actions"]
    # The stand-in model holds the newest pose it was sent: row 1 of the state.
    assert actions.field("action").field("qpos")[0].as_py() == [1.25] * 16


class TwoObservations(Node):
    """Feed a second observation once the first one's fate is recorded."""

    def send_output(self, name, values, metadata):
        """Record the output; stop after the second record."""
        self.outputs.append((name, values, metadata))
        records = [output for output in self.outputs if output[0] == "record"]
        if name == "status":
            super().send_output(name, values, metadata)
            self.outputs.pop()
        elif name == "record" and len(records) == 1:
            self.events.put(
                {
                    "type": "INPUT",
                    "id": "observation",
                    "value": make_observation(T0 + 1000, observation_id=2),
                    "metadata": make_metadata(T0 + 1000),
                }
            )
        elif name == "record":
            self.events.put({"type": "STOP"})


def test_a_request_without_a_reply_is_recorded_and_the_next_one_is_asked(
    monkeypatch, tmp_path, caplog
):
    """A lost request costs its observation, not the episode; the model is still reset."""
    caplog.set_level(logging.WARNING)
    model = FakeModel(horizon=3)
    node, error = run(
        monkeypatch,
        tmp_path,
        Service(model, lost=1),
        node=TwoObservations(),
        request_timeout_sec=0.1,
        infer_hz=1000,
    )
    assert error is None and "error" not in [status for status, _ in statuses(node)]
    lost, answered = [
        values.to_pylist()[0] for name, values, _ in node.outputs if name == "record"
    ]
    assert lost["reply"] is None and lost["timing"]["policy"] is None
    assert lost["decision"]["discard_reason"].startswith("no reply: ")
    assert lost["decision"]["no_request_reason"] is None
    # Given up after the timeout, not after the service's half second.
    waited = lost["timing"]["received_ns"] - lost["timing"]["sent_ns"]
    assert 0.1e9 <= waited < 0.4e9
    # Only the second request reached the model. It is the episode's first for
    # the model, so it carries the reset, and the arm still starts from rest.
    (request,) = model.requests
    assert request["obs"]["t_ns"] == T0 + 1000
    assert request["reset"] is True and request["restart"] is True
    assert answered["reply"]["chunk_id"] == request["id"]
    assert [name for name, _, _ in node.outputs].count("actions") == 1
    assert "gave no reply (1 in a row)" in caplog.text
    assert "answers again after 1 lost requests" in caplog.text


def test_the_token_comes_from_the_environment(monkeypatch, tmp_path):
    """Every request presents it; the settings never hold it."""
    service = Service(FakeModel(horizon=3), token="s3cret")
    node, error = run(monkeypatch, tmp_path, service, environ={TOKEN_ENV_VAR: "s3cret"})
    assert error is None
    assert service.tokens == ["Bearer s3cret"] * 2  # the handshake and the request
    assert [name for name, _, _ in node.outputs].count("actions") == 1


def test_a_refused_handshake_ends_the_startup_at_once(monkeypatch, tmp_path):
    """A wrong token is not waited out like a model that is still loading."""
    started = time.monotonic()
    node, error = run(
        monkeypatch,
        tmp_path,
        Service(FakeModel(), token="s3cret"),
        start_timeout_sec=30,
    )
    assert time.monotonic() - started < 5
    assert "answered 401" in str(error) and "access token" in str(error)
    assert statuses(node)[-1][0] == "error"
