"""The node's request loop against the stand-in model on a socket, without a Dora dataflow."""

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
from dora_openarm_local_policy_server.transport import SocketTransport
from dora_openarm_local_policy_server.wire import Channel

T0 = 1_700_000_000_000_000_000


class Node:
    """Feed Start and one observation once the node reports ready; stop after actions."""

    def __init__(self, observation=None):
        """Start with an empty event queue; ``observation`` is the one fed after Start."""
        self.events, self.outputs = queue.Queue(), []
        self.first = make_observation(T0) if observation is None else observation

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
                    "value": self.first,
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
        with connection:
            handler(Channel(connection))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    writer = SharedMemoryRingWriter(str(tmp_path))
    settings = {"transport_log_every": 0, **settings}
    config = Config(socket=path, start_timeout_sec=5, **settings)
    error = None
    transport = SocketTransport(path)
    try:
        bridge._main_dora(transport, config=config, shm_writer=writer)
    except Exception as exc:
        error = exc
    finally:
        transport.close()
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
    """Handshake, tell the observer what to send, send one request and publish timed rows."""
    model = FakeModel(horizon=5, state_history_dt_ns=(-50_000_000, 0))
    node, error = run(
        monkeypatch,
        tmp_path,
        lambda io: serve_connection(io, model),
        # The observer sends the state history the model asked for.
        node=Node(make_observation(T0, state_dt_ns=(-50_000_000, 0))),
        action_window_size=3,
    )
    assert error is None and [status for status, _ in statuses(node)] == [
        "loading",
        "ready",
    ]
    # At Start, before anything is asked, the node tells the observer what the model reads.
    names = [name for name, _, _ in node.outputs]
    assert names.count("observer_config") == 1
    assert (
        names.index("status", 1)
        < names.index("observer_config")
        < names.index("actions")
    )
    _, config, metadata = node.outputs[names.index("observer_config")]
    # Named for the attempt: the observer waits for the one of its own Start.
    assert metadata["episode_attempt_id"] == "attempt"
    assert config.type == bridge.OBSERVER_CONFIG_TYPE and config.to_pylist() == [
        {
            "cameras": [],
            "image_history_dt_ns": [0],
            "state_history_dt_ns": [-50_000_000, 0],
        }
    ]

    (request,) = model.requests
    assert request["reset"] is True and request["restart"] is True
    assert request["obs"]["prompt"] == "task" and request["obs"]["t_ns"] == T0
    assert set(request["obs"]["store"]) == {
        "path",
        "ring_size",
        "slot_count",
        "slot_size",
        "slot",
        "sequence",
        "payload_size",
    }
    assert request["obs"]["images"] == {"dt_ns": [0], "arrays": {}}
    assert request["obs"]["state"] == {
        "dt_ns": [-50_000_000, 0],
        "arrays": {"qpos": {"dtype": "<f4", "shape": [2, 16], "offset": 0}},
    }
    name, values, metadata = next(
        output for output in node.outputs if output[0] == "actions"
    )
    # One row per action, each with its time; the metadata only labels the chunk.
    assert values.type == pa.struct(
        [
            ("timestamp_ns", pa.int64()),
            ("action", pa.struct([("qpos", pa.list_(pa.float32()))])),
        ]
    )
    assert values.field("timestamp_ns").to_pylist() == [0, 33333333, 66666666]
    assert values.field("action").field("qpos")[0].as_py() == pytest.approx(
        [1.5] * 16
    )  # the stand-in model holds the newest pose
    assert set(metadata) == {
        "chunk_id",
        "reset",
        "episode_attempt_id",
        "start_attempt_id",
        "action_parts",
        "action_part_sizes",
    }
    assert metadata["reset"] is True
    assert metadata["chunk_id"] == request["id"]
    # The reply is recorded once, after the chunk went to the executor.
    assert [output[0] for output in node.outputs[-2:]] == ["actions", "record"]
    _, record, metadata = node.outputs[-1]
    assert len(record) == 1 and metadata == {"episode_attempt_id": "attempt"}
    (row,) = record.to_pylist()
    assert row["reply"]["chunk_id"] == request["id"]
    assert row["observation"]["timestamp_ns"] == T0 and row["observation"]["id"] == 1
    assert T0 < row["timing"]["observation_received_ns"] <= row["timing"]["sent_ns"]
    assert row["timing"]["sent_ns"] <= row["timing"]["received_ns"]
    assert len(row["reply"]["actions"]) == 5 and row["reply"]["window_rows"] == 3
    # Whoever records the run gets the model card with the ready status.
    ready = next(
        metadata
        for name, values, metadata in node.outputs
        if name == "status" and values[0].as_py() == "ready"
    )
    assert json.loads(ready["model_card"])["action"]["horizon"] == 5


def test_old_protocol_is_refused(monkeypatch, tmp_path):
    """Refuse a model that does not announce protocol 5."""

    def old_model(io):
        io.receive()
        io.send({"ready": True, "protocol": 4, "shm_slot_count": 3})
        io.receive()

    node, error = run(monkeypatch, tmp_path, old_model)
    assert "requires 5" in str(error)
    assert statuses(node)[-1][0] == "error" and "protocol" in statuses(node)[-1][1]
    assert "observer_config" not in [name for name, _, _ in node.outputs]


def test_model_error_text_reaches_the_status(monkeypatch, tmp_path):
    """Stop on an error reply and show the model's own text."""

    def failing(io):
        io.receive()
        io.send(FakeModel().handshake())
        io.receive()
        io.send({"error": "engine exploded", "released": []})  # no id
        io.receive()

    node, error = run(monkeypatch, tmp_path, failing)
    assert str(error) == "engine exploded" and statuses(node)[-1] == (
        "error",
        "engine exploded",
    )


class PlayingNode(Node):
    """An executor that adopts the first chunk and reports it completed 50 ns after T0."""

    def send_output(self, name, values, metadata):
        """Answer the first chunk with its receipts and observations around its end."""
        self.outputs.append((name, values, metadata))
        if name == "status":
            super().send_output(name, values, metadata)
            self.outputs.pop()
        elif name == "actions" and not self.played:
            self.played = True
            chunk_id = metadata["chunk_id"]
            completed = {
                "chunk_id": chunk_id,
                "status": "completed",
                "timestamp_ns": T0 + 50,
                "control_period_ns": 4_000_000,
            }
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
                        "value": make_observation(value)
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
    model = FakeModel(horizon=3)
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
    assert [request["restart"] for request in model.requests] == [True, True]
    second = node.records[-1][1].to_pylist()[0]
    assert second["decision"]["restart"] is True
    assert second["observation"]["timestamp_ns"] == T0 + 60


class AttemptsNode(Node):
    """Start attempt "a" among leftovers of an older one, then change the task to "b"."""

    start = {}  # more metadata of the start command

    def put(self, kind, value, attempt):
        """Queue one input; an attempt of None leaves the id out."""
        metadata = dict(self.start) if kind == "command" else make_metadata(value)
        metadata.pop("episode_attempt_id", None)
        if attempt is not None:
            metadata["episode_attempt_id"] = attempt
        self.events.put(
            {
                "type": "INPUT",
                "id": kind,
                "value": pa.array([value])
                if kind == "command"
                else make_observation(value),
                "metadata": metadata,
            }
        )

    def send_output(self, name, values, metadata):
        """Record the output and queue what the scenario does next."""
        self.outputs.append((name, values, metadata))
        records = [output for output in self.outputs if output[0] == "record"]
        if name == "status" and values[0].as_py() == "ready":
            self.put("command", "start", "a")
            self.put("observation", T0, "old")  # still on its way when Start came
            self.put("observation", T0 + 10, "a")
        elif name == "record" and len(records) == 1:
            self.put("observation", T0 + 20, "b")  # the task changed, without a Start
        elif name == "record" or (name == "status" and values[0].as_py() == "error"):
            self.events.put({"type": "STOP"})


def test_the_attempt_id_says_which_episode_an_observation_belongs_to(
    monkeypatch, tmp_path
):
    """Start's attempt fences what came before; a new attempt later is a new episode."""
    model = FakeModel(horizon=3)
    node, error = run(
        monkeypatch,
        tmp_path,
        lambda io: serve_connection(io, model),
        node=AttemptsNode(),
        infer_hz=1000,
    )
    assert error is None
    assert [
        (request["obs"]["t_ns"], request["meta"]["attempt"], request["reset"])
        for request in model.requests
    ] == [(T0 + 10, "a", True), (T0 + 20, "b", True)]
    # Each chunk goes to the executor under its own attempt, and names the
    # Start it was asked for under: the executor plays no other Start's chunk.
    assert [
        (metadata["episode_attempt_id"], metadata["start_attempt_id"])
        for name, _, metadata in node.outputs
        if name == "actions"
    ] == [("a", "a"), ("b", "a")]


class NoReceiptNode(Node):
    """After the first chunk, go on observing; the executor never answers it."""

    def send_output(self, name, values, metadata):
        """Record the output; observations follow the first chunk, then the end."""
        self.outputs.append((name, values, metadata))
        if name == "status":
            super().send_output(name, values, metadata)
            self.outputs.pop()
        elif name == "record":
            for index, delay in enumerate((0.05, 0.2, 0.3), start=1):
                event = {
                    "type": "INPUT",
                    "id": "observation",
                    "value": make_observation(T0 + index, observation_id=index + 1),
                    "metadata": make_metadata(T0 + index),
                }
                threading.Timer(delay, self.events.put, [event]).start()
            threading.Timer(0.4, self.events.put, [{"type": "STOP"}]).start()


def test_a_receipt_that_does_not_come_is_warned_about_once(
    monkeypatch, tmp_path, caplog
):
    """The arm's first chunk is waited for; whoever watches is told why nothing is asked."""
    monkeypatch.setattr(bridge, "RECEIPT_WARNING_SEC", 0.1)
    model = FakeModel(horizon=3)
    node, error = run(
        monkeypatch,
        tmp_path,
        lambda io: serve_connection(io, model),
        node=NoReceiptNode(),
        infer_hz=1000,
    )
    assert error is None and len(model.requests) == 1  # nothing more was asked
    (chunk_id,) = [m["chunk_id"] for name, _, m in node.outputs if name == "actions"]
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "No receipt from the executor" in record.getMessage()
    ]
    assert len(warnings) == 1 and chunk_id in warnings[0]


def start_with_params(monkeypatch, tmp_path, policy_params):
    """Run the attempts scenario with these parameters on Start; return what was asked."""
    model, node = FakeModel(horizon=3), AttemptsNode()
    node.start = {"policy_params": policy_params}
    _, error = run(
        monkeypatch,
        tmp_path,
        lambda io: serve_connection(io, model),
        node=node,
        infer_hz=1000,
    )
    return [request.get("params") for request in model.requests], error


def test_start_sets_the_model_params_of_the_whole_episode(monkeypatch, tmp_path):
    """Every request until the next Start carries them, a task change included."""
    assert start_with_params(monkeypatch, tmp_path, '{"denoising_steps": 4}') == (
        [{"denoising_steps": 4}] * 2,
        None,
    )


def test_params_the_node_cannot_read_are_an_error(monkeypatch, tmp_path):
    """They are not silently replaced by the model's defaults."""
    requests, error = start_with_params(monkeypatch, tmp_path, "denoising_steps=4")
    assert requests == [] and "policy_params must be a JSON object" in str(error)


def test_a_start_without_an_attempt_id_is_an_error(monkeypatch, tmp_path):
    """Nothing could tell this episode's observations and receipts from another's."""

    class Unnamed(AttemptsNode):
        def send_output(self, name, values, metadata):
            self.outputs.append((name, values, metadata))
            if name == "status" and values[0].as_py() == "ready":
                self.put("command", "start", None)

    model = FakeModel(horizon=3)
    node, error = run(
        monkeypatch, tmp_path, lambda io: serve_connection(io, model), node=Unnamed()
    )
    assert "episode_attempt_id" in str(error) and statuses(node)[-1][0] == "error"
    assert model.requests == []


def test_the_transport_log_has_what_the_latency_analysis_reads(
    monkeypatch, tmp_path, capsys
):
    """The line is parsed by name downstream; a renamed field would silently drop out."""
    model = FakeModel(horizon=5)
    _, error = run(
        monkeypatch,
        tmp_path,
        lambda io: serve_connection(io, model),
        node=Node(make_observation(T0)),
        transport_log_every=1,
    )
    assert error is None
    (line,) = [
        line
        for line in capsys.readouterr().out.splitlines()
        if "[local-policy timing]" in line
    ]
    fields = dict(item.split("=", 1) for item in line.split()[2:])
    # The workspace's latency analysis reads these by name.
    for key in ("socket_rtt", "loop", "queued", "prepare_input", "next_request_wait"):
        assert fields[key].endswith("ms") and float(fields[key][:-2]) >= 0
    assert (fields["actions"], fields["reset"], fields["dropped_stale"]) == (
        "5",
        "True",
        "0",
    )


def observation_with_id(value):
    """Build an observation that only carries its id."""
    return pa.StructArray.from_arrays(
        [pa.array([value], type=pa.int64())], names=["id"]
    )


def test_an_observation_id_going_back_is_warned_about_but_starts_no_episode(caplog):
    """Only Start and a new attempt id start an episode; a smaller id is only reported."""
    reading = bridge._Reader(timing_every=0)
    bridge._note_observation_id(observation_with_id(10), reading)
    bridge._note_observation_id(observation_with_id(11), reading)
    assert not caplog.records
    bridge._note_observation_id(observation_with_id(3), reading)
    assert "went back from 11 to 3" in caplog.text
    assert reading.previous_observation_id == 3
