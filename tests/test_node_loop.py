"""The node's socket loop against the stand-in model, without a Dora dataflow."""

import json
import queue
import socket
import threading

import pyarrow as pa
import pytest

from conftest import make_metadata, make_observation, receipt_for, receipt_message
from dora_openarm_local_policy_server import main as bridge
from dora_openarm_local_policy_server.config import Config
from dora_openarm_local_policy_server.fake_model import FakeModel, serve_connection
from dora_openarm_local_policy_server.shm_ring import SharedMemoryRingWriter

T0 = 1_700_000_000_000_000_000


class Node:
    """Feed Start and one observation once the node reports ready; stop after actions."""

    def __init__(self):
        """Start with an empty event queue."""
        self.events, self.outputs = queue.Queue(), []

    def next(self, timeout):
        """Return the next queued event, or a timeout error like Dora does."""
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            return {
                "type": "ERROR",
                "error": "Timeout event stream error: Receiver timed out",
            }

    def send_output(self, name, values, metadata):
        """Record the output and queue what the scenario does next."""
        self.outputs.append((name, values, metadata))
        if name == "status" and values[0].as_py() == "ready":
            self.events.put(
                {
                    "type": "INPUT",
                    "id": "command",
                    "value": pa.array(["start"]),
                    "metadata": {"episode_attempt_id": "attempt"},
                }
            )
            self.events.put(
                {
                    "type": "INPUT",
                    "id": "observation",
                    "value": make_observation(),
                    "metadata": make_metadata(T0),
                }
            )
        elif name == "record" or (name == "status" and values[0].as_py() == "error"):
            self.events.put({"type": "STOP"})


def run(monkeypatch, tmp_path, handler, node=None, **settings):
    """Run the node's loop against ``handler`` serving one socket connection."""
    node = node or Node()
    monkeypatch.setattr(bridge.dora, "Node", lambda: node)
    path = str(tmp_path / "policy.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)

    def serve():
        connection, _ = server.accept()
        with connection, connection.makefile("rw", encoding="utf-8") as io:
            handler(io)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    writer = SharedMemoryRingWriter(str(tmp_path))
    config = Config(
        socket=path, loop_timing_log_every=0, start_timeout_sec=5, **settings
    )
    error = None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            bridge._main_dora(sock, config=config, shm_writer=writer)
    except Exception as exc:
        error = exc
    finally:
        writer.close()
        server.close()
    thread.join(timeout=5)
    return node, error


def statuses(node):
    """List the (status, message) pairs the node published."""
    return [
        (values[0].as_py(), metadata.get("message"))
        for name, values, metadata in node.outputs
        if name == "status"
    ]


def test_handshake_request_and_actions(monkeypatch, tmp_path):
    """Handshake, send one protocol-3 request and publish timed rows."""
    model = FakeModel(horizon=5)
    node, error = run(
        monkeypatch,
        tmp_path,
        lambda io: serve_connection(io, model),
        action_window_size=3,
    )
    assert error is None and [status for status, _ in statuses(node)] == [
        "loading",
        "ready",
    ]
    (request,) = model.requests
    assert request["reset"] is True and request["obs"]["prompt"] == ""
    store = request["obs"]["arrays"]["store"]
    assert set(store) == {
        "path",
        "ring_size",
        "slot_count",
        "slot_size",
        "slot",
        "sequence",
        "payload_size",
    }
    assert request["obs"]["arrays"]["fields"] == [
        {"name": "position", "dtype": "<f4", "shape": [1, 16], "offset": 0}
    ]
    name, values, metadata = next(
        output for output in node.outputs if output[0] == "actions"
    )
    # One row per action, each with its time; the metadata only labels the chunk.
    assert values.type == pa.struct(
        [("timestamp_ns", pa.int64()), ("action", pa.list_(pa.float32()))]
    )
    assert values.field("timestamp_ns").to_pylist() == [0, 33333333, 66666666]
    assert values.field("action")[0].as_py() == pytest.approx(
        [0.5] * 16
    )  # the stand-in model holds the pose
    assert set(metadata) == {"chunk_id", "reset", "episode_attempt_id"}
    assert metadata["reset"] is True
    assert metadata["chunk_id"] == request["id"]
    assert all(value is not None for value in metadata.values())
    # The reply is recorded once, after the chunk went to the executor.
    assert [output[0] for output in node.outputs[-2:]] == ["actions", "record"]
    _, record, metadata = node.outputs[-1]
    assert record.type == bridge.RECORD_TYPE and len(record) == 1
    assert metadata == {"episode_attempt_id": "attempt"}
    (row,) = record.to_pylist()
    assert row["chunk_id"] == request["id"] and row["observation_timestamp_ns"] == T0
    assert row["observation_id"] == 1
    assert len(row["actions"]) == 5 and row["window_rows"] == 3
    # Whoever records the run gets the model card with the ready status.
    ready = next(
        metadata
        for name, values, metadata in node.outputs
        if name == "status" and values[0].as_py() == "ready"
    )
    assert json.loads(ready["model_card"])["action"]["horizon"] == 5


def test_old_protocol_is_refused(monkeypatch, tmp_path):
    """Refuse a model that does not announce protocol 3."""

    def old_model(io):
        io.readline()
        io.write(
            json.dumps({"ready": True, "input_mode": "copy", "shm_slot_count": 3})
            + "\n"
        )
        io.flush()
        io.readline()

    node, error = run(monkeypatch, tmp_path, old_model)
    assert "requires 3" in str(error)
    assert statuses(node)[-1][0] == "error" and "protocol" in statuses(node)[-1][1]


def test_model_error_text_reaches_the_status(monkeypatch, tmp_path):
    """Stop on an error reply and show the model's own text."""

    def failing(io):
        io.readline()
        io.write(json.dumps(FakeModel().handshake()) + "\n")
        io.flush()
        io.readline()
        io.write(
            json.dumps({"error": "engine exploded", "released": []}) + "\n"
        )  # no id
        io.flush()
        io.readline()

    node, error = run(monkeypatch, tmp_path, failing)
    assert str(error) == "engine exploded" and statuses(node)[-1] == (
        "error",
        "engine exploded",
    )


class PlayingNode(Node):
    """An executor that adopts the first chunk and reports it completed 50 ms after T0."""

    def send_output(self, name, values, metadata):
        """Answer the first chunk with its receipts and observations around its end."""
        self.outputs.append((name, values, metadata))
        if name == "status":
            super().send_output(name, values, metadata)
            self.outputs.pop()
        elif name == "actions" and not self.played:
            self.played = True
            chunk_id = metadata["chunk_id"]
            completed = {"chunk_id": chunk_id, "status": "completed", "timestamp_ns": T0 + 50}
            for kind, value in (
                ("receipt", receipt_for(chunk_id, T0 + 5, [[0.0] * 16] * 3)),
                ("observation", T0 + 10),  # the arm is moving
                ("receipt", completed),
                ("observation", T0 + 40),  # taken before the arm came to rest
                ("observation", T0 + 60),
            ):
                self.events.put(
                    {
                        "type": "INPUT",
                        "id": kind,
                        "value": make_observation()
                        if kind == "observation"
                        else receipt_message(value),
                        "metadata": make_metadata(value)
                        if kind == "observation"
                        else {"episode_attempt_id": "attempt"},
                    }
                )
        elif name == "record" and len(self.records) == 2:
            self.events.put({"type": "STOP"})

    played = False

    @property
    def records(self):
        """Every request record published so far."""
        return [output for output in self.outputs if output[0] == "record"]


def test_stop_and_go_asks_again_only_from_an_observation_at_rest(monkeypatch, tmp_path):
    """The second request waits for the completed receipt and an observation after it."""
    model = FakeModel(horizon=3, timestamp=True)
    node, error = run(
        monkeypatch,
        tmp_path,
        lambda io: serve_connection(io, model),
        node=PlayingNode(),
        inference_mode="stop-and-go",
        infer_hz=1000,
    )
    assert error is None
    assert [request["obs"]["t_ns"] for request in model.requests] == [T0, T0 + 60]
    second = node.records[-1][1].to_pylist()[0]
    assert second["restart_reason"] == "stop-and-go"
