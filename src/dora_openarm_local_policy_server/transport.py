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

"""The two ways a request reaches the model.

The message describes the observation's arrays the same either way. A local
model is told the ring slot they lie in; a model reached by HTTP is sent the
slot's bytes after the message, in one POST.
"""

import contextlib
from dataclasses import dataclass
import http.client
import os
import socket
import ssl
import time
import urllib.parse

from dora_openarm_local_policy_server.protocol import parse_handshake
from dora_openarm_local_policy_server.wire import Channel, arrays, pack, unpack

# The HTTP header giving the length of the message a request body starts with.
MESSAGE_LENGTH = "Message-Length"

# The environment variable holding the access token of a model reached by HTTP.
TOKEN_ENV_VAR = "OPENARM_POLICY_TOKEN"


@dataclass
class Exchange:
    """One request and what came back, with when each step was done (perf_counter_ns)."""

    reply: dict | None  # None: no reply came, and ``error`` says why
    error: str | None
    encoded_ns: int
    sent_ns: int
    answered_ns: int
    decoded_ns: int


class SocketTransport:
    """A model on this machine: one message each way, the arrays stay in the ring."""

    # The model reads the ring itself and says when it is done with a slot.
    reads_ring = True

    def __init__(self, path):
        """Create the socket; ``handshake`` connects it."""
        self.path = path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.channel = Channel(self.sock)

    def handshake(self, timeout, stopped):
        """Wait for the model to listen, then ask it who it is."""
        deadline = time.monotonic() + timeout
        while not stopped.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Policy startup timed out after {timeout}s: {self.path}"
                )
            self.sock.settimeout(remaining)
            try:
                self.sock.connect(self.path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                stopped.wait(min(0.1, remaining))
        else:
            raise InterruptedError("Policy startup cancelled")
        self.channel.send({"ping": True})
        response = self.channel.receive()
        if response is None:
            raise ConnectionError("Policy server closed the readiness handshake")
        handshake = parse_handshake(response)
        self.sock.settimeout(None)
        return handshake

    def ask(self, wire, written):
        """Send one request and wait for its reply; a lost connection ends the node."""
        data = pack(wire)
        encoded_ns = time.perf_counter_ns()
        self.channel.write(data)
        sent_ns = time.perf_counter_ns()
        response = self.channel.receive()
        answered_ns = time.perf_counter_ns()
        if response is None:
            raise ConnectionError("Policy server disconnected")
        reply = arrays(response)
        return Exchange(
            reply, None, encoded_ns, sent_ns, answered_ns, time.perf_counter_ns()
        )

    def interrupt(self):
        """Wake a thread waiting in ``handshake`` or ``ask``."""
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)

    def close(self):
        """Close the connection."""
        self.sock.close()


class HttpTransport:
    """A model reached by HTTP(S): the arrays travel in the request body.

    GET answers the handshake. A POST body is the request message followed by
    the bytes of the ring slot its arrays are described in, sent from the ring
    as they lie; the reply is the message a local model sends. A request that
    gets no reply is reported, not raised: the network may be back for the
    next one.
    """

    reads_ring = False

    def __init__(self, url, ring, *, timeout, token=None):
        """Read the address; nothing is connected until the first request."""
        parts = urllib.parse.urlsplit(url)
        self.url = url
        self.secure = parts.scheme == "https"
        self.host, self.port = parts.hostname, parts.port
        self.target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        self.ring, self.timeout = ring, timeout
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.connection = None

    def _connect(self, timeout):
        if self.connection is None:
            if self.secure:
                self.connection = http.client.HTTPSConnection(
                    self.host,
                    self.port,
                    timeout=timeout,
                    context=ssl.create_default_context(),
                )
            else:
                self.connection = http.client.HTTPConnection(
                    self.host, self.port, timeout=timeout
                )
        elif self.connection.sock is not None:
            self.connection.sock.settimeout(timeout)
        self.connection.timeout = timeout
        return self.connection

    def _drop(self):
        connection, self.connection = self.connection, None
        if connection is not None:
            with contextlib.suppress(OSError):
                connection.close()

    def handshake(self, timeout, stopped):
        """Ask until the service answers; a refusal other than "not yet" ends the wait."""
        deadline = time.monotonic() + timeout
        while not stopped.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Policy startup timed out after {timeout}s: {self.url}"
                )
            try:
                connection = self._connect(min(self.timeout, remaining))
                connection.request("GET", self.target, headers=self.headers)
                response = connection.getresponse()
                body = response.read()
            except (OSError, http.client.HTTPException):
                self._drop()
                stopped.wait(min(0.5, remaining))
                continue
            if response.status == 503:  # still loading
                stopped.wait(min(0.5, remaining))
                continue
            if response.status != 200:
                raise RuntimeError(
                    f"Policy server {self.url} answered {response.status}: "
                    f"{body[:200].decode(errors='replace')}"
                )
            return parse_handshake(unpack(body))
        raise InterruptedError("Policy startup cancelled")

    def ask(self, wire, written):
        """Send one request with its arrays and wait for the reply."""
        # No ring is named: the offsets count from the bytes after the message.
        obs = dict(wire["obs"])
        payload = self.ring.payload(obs.pop("store"))
        message = pack({**wire, "obs": obs})
        encoded_ns = sent_ns = answered_ns = time.perf_counter_ns()
        reply = error = None
        try:
            connection = self._connect(self.timeout)
            connection.request(
                "POST",
                self.target,
                body=iter((message, payload)),
                headers={
                    **self.headers,
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(len(message) + len(payload)),
                    MESSAGE_LENGTH: str(len(message)),
                },
            )
            sent_ns = answered_ns = time.perf_counter_ns()
            response = connection.getresponse()
            answer = response.read()
            answered_ns = time.perf_counter_ns()
            # 400: the model refused the request and says why, as on the socket.
            if response.status in (200, 400):
                reply = unpack(answer)
            else:
                error = f"HTTP {response.status}"
                self._drop()
        except (OSError, http.client.HTTPException, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._drop()
        finally:
            payload.release()  # the ring's bytes are not kept
        return Exchange(
            reply, error, encoded_ns, sent_ns, answered_ns, time.perf_counter_ns()
        )

    def interrupt(self):
        """Wake a thread waiting in ``handshake`` or ``ask``."""
        connection = self.connection
        sock = None if connection is None else connection.sock
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def close(self):
        """Close the connection."""
        self._drop()


def open_transport(config, ring, environ=None):
    """Return the transport the settings name: ``socket`` or ``url``."""
    if config.url is None:
        return SocketTransport(config.socket)
    environ = os.environ if environ is None else environ
    return HttpTransport(
        config.url,
        ring,
        timeout=config.request_timeout_sec,
        token=environ.get(TOKEN_ENV_VAR) or None,
    )
