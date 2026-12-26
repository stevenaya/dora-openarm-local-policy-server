"""The node's loop against a model reached by HTTP: the arrays travel after the message."""

import http.server
import logging
import socket
import ssl
import subprocess
import threading
import time

import numpy as np
import pytest

from conftest import make_metadata, make_observation
from dora_openarm_local_policy_server import main as bridge
from dora_openarm_local_policy_server.config import Config
from dora_openarm_local_policy_server.fake_model import FakeModel
from dora_openarm_local_policy_server.shm_ring import SharedMemoryRingWriter
from dora_openarm_local_policy_server.transport import open_transport
from dora_openarm_local_policy_server.wire import pack, unpack
from test_node_loop import T0, Node, statuses


class Service(http.server.ThreadingHTTPServer):
    """The stand-in model behind HTTP, as the runtime serves it."""

    daemon_threads = True

    def __init__(self, model, *, token=None, lost=0, lost_for=0.5, cert=None, key=None):
        """``lost``: so many first requests are sat on for ``lost_for`` s, never reaching the model.

        With ``cert`` and ``key`` the service speaks https.
        """
        self.model, self.token = model, token
        self.lost, self.lost_for = lost, lost_for
        self.tokens = []  # the Authorization header of every request
        self.payloads = []  # the bytes after the message of every request the model got
        super().__init__(("127.0.0.1", 0), Handler)
        self.scheme = "http" if cert is None else "https"
        if cert is not None:
            context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            context.load_cert_chain(cert, key)
            self.socket = context.wrap_socket(self.socket, server_side=True)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        """Where the node finds the service."""
        return f"{self.scheme}://127.0.0.1:{self.server_address[1]}/policy"


class Handler(http.server.BaseHTTPRequestHandler):
    """GET: the handshake. POST: one request message, then the bytes of its arrays."""

    protocol_version = "HTTP/1.1"

    def _send(self, status, reply):
        body = pack(reply)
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
        head = int(self.headers["Message-Length"])
        self.server.payloads.append(body[head:])
        self._send(200, self.server.model.infer(unpack(body[:head]), body[head:]))

    def log_message(self, *args):  # noqa: D102
        pass


def run(monkeypatch, tmp_path, service, node=None, **settings):
    """Run the node's loop against ``service``."""
    node = node or Node()
    monkeypatch.setattr(bridge.dora, "Node", lambda: node)
    writer = SharedMemoryRingWriter(str(tmp_path))
    settings = {"transport_log_every": 0, "start_timeout_sec": 5, **settings}
    config = Config(url=service.url, **settings)
    transport = open_transport(config, writer)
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


def test_the_arrays_travel_after_the_message(monkeypatch, tmp_path):
    """The model is sent the state itself, not the ring it lies in."""
    model = FakeModel(horizon=3, state_history_dt_ns=(-50_000_000, 0))
    service = Service(model)
    node, error = run(
        monkeypatch,
        tmp_path,
        service,
        node=Node(make_observation(T0, value=0.25, state_dt_ns=(-50_000_000, 0))),
    )
    assert error is None and [status for status, _ in statuses(node)] == [
        "loading",
        "ready",
    ]
    (request,) = model.requests
    # No ring is named: the two rows the observer sent lie in the bytes after
    # the message, where the message says.
    assert "store" not in request["obs"]
    (described,) = request["obs"]["state"]["arrays"].values()
    assert described["dtype"] == "<f4" and described["shape"] == [2, 16]
    (payload,) = service.payloads
    qpos = np.frombuffer(payload, "<f4", 32, described["offset"]).reshape(2, 16)
    assert qpos.tolist() == [[0.25] * 16, [1.25] * 16]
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


def test_the_token_comes_from_its_file(monkeypatch, tmp_path):
    """Every request presents it; the settings only name the file."""
    token_file = tmp_path / "token"
    token_file.write_text("s3cret\n")
    service = Service(FakeModel(horizon=3), token="s3cret")
    node, error = run(monkeypatch, tmp_path, service, token_file=token_file)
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


def test_an_https_service_is_asked_only_when_its_certificate_is_trusted(
    monkeypatch, tmp_path
):
    """A self-signed one has to be named; waiting for it to become trusted is no use."""
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-nodes", "-days", "1", "-subj", "/CN=test"]
        + ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1"]
        + ["-addext", "subjectAltName=IP:127.0.0.1"]
        + ["-out", str(cert), "-keyout", str(key)],
        check=True,
        capture_output=True,
    )
    started = time.monotonic()
    service = Service(FakeModel(horizon=3), cert=cert, key=key)
    node, error = run(monkeypatch, tmp_path, service, start_timeout_sec=30)
    assert time.monotonic() - started < 5
    assert "is not trusted: self-signed certificate" in str(error)
    assert statuses(node)[-1][0] == "error" and service.tokens == []

    service = Service(FakeModel(horizon=3), cert=cert, key=key)
    node, error = run(monkeypatch, tmp_path, service, ca_file=cert)
    assert error is None
    assert [name for name, _, _ in node.outputs].count("actions") == 1


def test_a_startup_that_timed_out_says_what_it_ran_into(monkeypatch, tmp_path):
    """An address where nothing listens is told apart from a model still loading."""
    service = Service(FakeModel())
    service.shutdown()
    service.server_close()
    transport = open_transport(Config(url=service.url), None)
    with pytest.raises(TimeoutError, match="ConnectionRefusedError"):
        transport.handshake(0.2, threading.Event())


def test_an_empty_token_file_stops_startup(tmp_path):
    """It is a mistake, not a model that asks for no token."""
    token_file = tmp_path / "token"
    token_file.write_text("\n")
    with pytest.raises(ValueError, match="is empty"):
        open_transport(Config(url="http://127.0.0.1:1", token_file=token_file), None)


@pytest.mark.parametrize("host", ["8.8.8.8", "[2001:4860:4860::8888]", "model.example"])
def test_http_is_not_used_beyond_the_local_network(monkeypatch, host):
    """Neither the token nor an image may cross it in the clear; a name counts as its address."""
    resolve = socket.getaddrinfo

    def getaddrinfo(name, *args, **kwargs):
        return resolve("8.8.8.8" if name == "model.example" else name, *args, **kwargs)

    connected = []
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(
        socket, "create_connection", lambda *a, **k: connected.append(a)
    )
    transport = open_transport(Config(url=f"http://{host}:8000"), None)
    with pytest.raises(ValueError, match="outside the local network"):
        transport.handshake(5, threading.Event())
    assert connected == []
