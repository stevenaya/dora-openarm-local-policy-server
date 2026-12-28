"""The node's request loop against the stand-in model on a socket, without a Dora dataflow."""

import json
import queue
import socket
import threading
import time

import pyarrow as pa
import pytest

from conftest import make_metadata, make_observation, receipt_for, receipt_message
from dora_openarm_local_policy_server import main as bridge
from dora_openarm_local_policy_server import protocol
from dora_openarm_local_policy_server.config import Config
from dora_openarm_local_policy_server.fake_model import FakeModel, serve_connection
from dora_openarm_local_policy_server.shm_ring import SharedMemoryRingWriter
from dora_openarm_local_policy_server.transport import SocketTransport
from dora_openarm_local_policy_server.wire import Channel
from dora_openarm_local_policy_server.wire import arrays as wire_arrays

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


def test_without_a_timeout_the_node_waits_for_a_model_that_starts_late(tmp_path):
    """With no start timeout set, a model that listens later is still met."""
    path = str(tmp_path / "late.sock")

    def late():
        time.sleep(0.5)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(path)
        server.listen(1)
        connection, _ = server.accept()
        with connection:
            serve_connection(Channel(connection), FakeModel(horizon=5))

    threading.Thread(target=late, daemon=True).start()
    transport = SocketTransport(path)
    try:
        handshake = transport.handshake(None, threading.Event())
    finally:
        transport.close()
    assert isinstance(handshake, protocol.Handshake)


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
            "prepare": [],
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
    # The record keeps when each history row was sampled, the two tables apart.
    assert row["observation"]["image_timestamps_ns"] == [T0]
    assert row["observation"]["state_timestamps_ns"] == [T0 - 50_000_000, T0]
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


def test_the_observer_config_carries_how_the_card_wants_images_made():
    """What the card says of a camera's images reaches the observer as it is."""

    class Outputs:
        def __init__(self):
            self.sent = []

        def send_output(self, name, value, metadata):
            self.sent.append((name, value, metadata))

    reply = FakeModel().handshake()
    reply["card"]["observation"]["images"] = {
        "cameras": ["camera_head_left", "camera_ceiling"],
        "history_dt_ns": [0],
        "prepare": {
            "camera_head_left": {
                "source": [1280, 720],
                "crop": [32, 18, 1248, 702],
                "size": [320, 224],
                "interpolation": "linear",
                "encoding": "jpeg",
                "jpeg_quality": 90,
            }
        },
    }
    card = protocol.parse_handshake(reply).card
    node = Outputs()
    bridge._send_observer_config(node, card, "attempt")
    ((name, value, metadata),) = node.sent
    assert name == "observer_config" and metadata["episode_attempt_id"] == "attempt"
    assert value.to_pylist()[0]["prepare"] == [
        {
            "camera": "camera_head_left",
            "source": [1280, 720],
            "crop": [32, 18, 1248, 702],
            "size": [320, 224],
            "interpolation": "linear",
            "encoding": "jpeg",
            "jpeg_quality": 90,
        }
    ]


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

    def answer(self, receipt, attempt):
        """Queue the executor's receipt of a chunk that was asked for in ``attempt``."""
        self.events.put(
            {
                "type": "INPUT",
                "id": "receipt",
                "value": receipt_message(receipt),
                "metadata": {"episode_attempt_id": attempt},
            }
        )

    def refuse(self, metadata):
        """Have the executor refuse the chunk with this metadata: no plan runs."""
        refused = {"status": "rejected", "timestamp_ns": T0}
        self.answer(
            {"chunk_id": metadata["chunk_id"], **refused},
            metadata["episode_attempt_id"],
        )

    def send_output(self, name, values, metadata):
        """Record the output and queue what the scenario does next."""
        self.outputs.append((name, values, metadata))
        records = [output for output in self.outputs if output[0] == "record"]
        if name == "status" and values[0].as_py() == "ready":
            self.put("command", "start", "a")
            self.put("observation", T0, "old")  # still on its way when Start came
            self.put("observation", T0 + 10, "a")
        elif name == "actions":
            self.refuse(metadata)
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


class ChangedInMotion(AttemptsNode):
    """Change the task while the chunk of the first one runs."""

    def send_output(self, name, values, metadata):
        """Record the output and queue the executor's receipts and the observations."""
        self.outputs.append((name, values, metadata))
        asked = [output for output in self.outputs if output[0] == "record"]
        if name == "status" and values[0].as_py() == "ready":
            self.put("command", "start", "first")
            self.put("observation", T0 + 10, "first")
        elif name == "actions" and metadata["episode_attempt_id"] == "first":
            chunk_id = metadata["chunk_id"]
            if metadata["reset"] and len(values) == 1:
                # The chunk that stops the arm, answered after one more observation.
                self.put("observation", T0 + 50, "second")
                self.answer(receipt_for(chunk_id, T0 + 60, [[1.0] * 16]), "first")
                done = {"status": "completed", "timestamp_ns": T0 + 60}
                self.answer({"chunk_id": chunk_id, **done}, "first")
                self.put("observation", T0 + 70, "second")
                return
            # A plan of a minute from now: it is still running when the task changes.
            minute = receipt_for(
                chunk_id, time.time_ns(), [[1.0] * 16] * 61, step_ns=10**9
            )
            self.answer(minute, "first")
            self.put("observation", T0 + 30, "second")
        elif len(asked) == 3 or (name == "status" and values[0].as_py() == "error"):
            self.events.put({"type": "STOP"})


def test_a_task_change_in_stop_and_go_stops_the_arm_before_the_model_is_asked(
    monkeypatch, tmp_path
):
    """The stopping chunk goes out under the old attempt and the same Start; its receipt is awaited."""
    model = FakeModel(horizon=3)
    node, error = run(
        monkeypatch,
        tmp_path,
        lambda io: serve_connection(io, model),
        node=ChangedInMotion(),
        inference_mode="stop-and-go",
        infer_hz=1000,
    )
    assert error is None
    first, second = model.requests
    assert first["meta"]["attempt"] == "first" and first["obs"]["t_ns"] == T0 + 10
    assert second["meta"]["attempt"] == "second" and second["obs"]["t_ns"] == T0 + 70
    assert second["reset"] is True and second["restart"] is True
    assert [
        (len(values), metadata["episode_attempt_id"], metadata["start_attempt_id"])
        for name, values, metadata in node.outputs
        if name == "actions"
    ] == [(3, "first", "first"), (1, "first", "first"), (3, "second", "first")]


class ResumedNode(AttemptsNode):
    """Start "a"; after its chunk an intervention, then Resume as "c"."""

    def send_output(self, name, values, metadata):
        """Record the output and queue what the scenario does next."""
        self.outputs.append((name, values, metadata))
        records = [output for output in self.outputs if output[0] == "record"]
        if name == "status" and values[0].as_py() == "ready":
            self.put("command", "start", "a")
            self.put("observation", T0 + 10, "a")
        elif name == "record" and len(records) == 1:
            self.put("command", "intervene", None)
            self.put("observation", T0 + 20, "a")  # the arms are moved by hand
            self.put("command", "resume", "c")
            self.put("observation", T0 + 30, "c")
        elif name == "record" or (name == "status" and values[0].as_py() == "error"):
            self.events.put({"type": "STOP"})


def test_a_resume_begins_an_episode_as_a_start_does(monkeypatch, tmp_path):
    """After an intervention the model is asked again, about a new episode."""
    model = FakeModel(horizon=3)
    node, error = run(
        monkeypatch,
        tmp_path,
        lambda io: serve_connection(io, model),
        node=ResumedNode(),
        infer_hz=1000,
    )
    assert error is None
    # Nothing is asked during the intervention; the Resume's first request
    # waits for no receipt of the episode before.
    assert [
        (request["obs"]["t_ns"], request["meta"]["attempt"], request["reset"])
        for request in model.requests
    ] == [(T0 + 10, "a", True), (T0 + 30, "c", True)]
    assert [
        [
            (metadata["episode_attempt_id"], metadata.get("start_attempt_id"))
            for name, _, metadata in node.outputs
            if name == kind
        ]
        for kind in ("observer_config", "actions")
    ] == [[("a", None), ("c", None)], [("a", "a"), ("c", "c")]]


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


class KeptInput(Node):
    """Ten observations, each with its own pose; the executor adopts the first chunk."""

    def __init__(self):
        """Start with the observation that holds 1.0; the n-th holds n."""
        super().__init__(make_observation(T0, value=1.0))

    def feed(self, numbers):
        """Queue the observations with these numbers."""
        for number in numbers:
            self.events.put(
                {
                    "type": "INPUT",
                    "id": "observation",
                    "value": make_observation(T0 + number, value=float(number)),
                    "metadata": make_metadata(T0 + number),
                }
            )

    def send_output(self, name, values, metadata):
        """Record the output and queue what the scenario does next."""
        if name == "status":
            return super().send_output(name, values, metadata)
        self.outputs.append((name, values, metadata))
        if name == "actions" and metadata["reset"]:
            # Five observations for a ring of four slots, then the receipt that
            # lets the node ask again.
            self.feed(range(2, 7))
            receipt = receipt_for(metadata["chunk_id"], T0 + 5, [[0.0] * 16] * 300)
            self.events.put(
                {
                    "type": "INPUT",
                    "id": "receipt",
                    "value": receipt_message(receipt),
                    "metadata": {"episode_attempt_id": "attempt"},
                }
            )
        elif name == "record":
            asked = values.to_pylist()[0]["observation"]["timestamp_ns"] - T0
            if asked == 6:
                self.feed(range(7, 11))
            elif asked == 10:
                self.events.put({"type": "STOP"})


def test_an_input_the_model_keeps_is_not_overwritten_until_it_is_released(
    monkeypatch, tmp_path
):
    """A model that reads its input in place says when it is done with each one."""
    model, first, seen = FakeModel(horizon=3), {}, {}

    def keeping(io):
        io.receive()
        io.send({**model.handshake(), "shm_slot_count": 4})  # three and one kept
        while (request := io.receive()) is not None:
            request = wire_arrays(request)
            reply = model.infer(request)
            obs = request["obs"]
            if not first:
                first.update(store=obs["store"], qpos=obs["state"]["arrays"]["qpos"])
                reply["released"] = []  # the first input is still being read
            else:
                # What the first input's slot holds by now.
                kept = model._array(first["store"], first["qpos"])
                seen[obs["t_ns"] - T0] = float(kept[0, 0])
                reply["released"].append(first["store"]["sequence"])
            io.send(reply)
        model.close()

    _, error = run(monkeypatch, tmp_path, keeping, node=KeptInput(), infer_hz=1000)
    assert error is None
    # Five observations later the kept input is still there; released, its slot
    # is used again within the next four.
    assert seen[6] == 1.0 and seen[10] != 1.0


def test_nothing_is_asked_before_start(monkeypatch, tmp_path):
    """An observation that comes while no episode runs is not shown to the model."""

    class NoStart(AttemptsNode):
        def send_output(self, name, values, metadata):
            self.outputs.append((name, values, metadata))
            if name == "status" and values[0].as_py() == "ready":
                self.put("observation", T0, None)
                threading.Timer(0.3, self.events.put, [{"type": "STOP"}]).start()

    model = FakeModel(horizon=3)
    node, error = run(
        monkeypatch, tmp_path, lambda io: serve_connection(io, model), node=NoStart()
    )
    assert error is None and model.requests == []
    assert {name for name, _, _ in node.outputs} == {"status"}


class StoppedWhileAsking(Node):
    """Stop is queued by the model itself, so it is in before the reply."""

    def send_output(self, name, values, metadata):
        """Record the output; only the ready status drives the scenario."""
        if name == "status":
            super().send_output(name, values, metadata)
        else:
            self.outputs.append((name, values, metadata))


def test_a_reply_that_comes_after_stop_moves_nothing(monkeypatch, tmp_path):
    """What was asked for before Stop is neither executed nor recorded."""
    node, model = StoppedWhileAsking(), FakeModel(horizon=3)

    def slow(io):
        io.receive()
        io.send(model.handshake())
        request = wire_arrays(io.receive())
        node.events.put(
            {
                "type": "INPUT",
                "id": "command",
                "value": pa.array(["stop"]),
                "metadata": {},
            }
        )
        while not node.events.empty():
            time.sleep(0.01)
        time.sleep(0.1)  # the reader has taken Stop; let it apply it
        io.send(model.infer(request))
        time.sleep(0.2)  # the reply is read while the node is still running
        node.events.put({"type": "STOP"})
        io.receive()
        model.close()

    _, error = run(monkeypatch, tmp_path, slow, node=node)
    assert error is None and len(model.requests) == 1
    assert {name for name, _, _ in node.outputs} == {"status", "observer_config"}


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


def test_the_timing_line_says_where_an_observations_time_went(
    monkeypatch, tmp_path, capsys
):
    """Printed for every Nth observation, with each step of the way to the model and back."""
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
    for key in ("round_trip", "loop", "queued", "prepare_input", "next_request_wait"):
        assert fields[key].endswith("ms") and float(fields[key][:-2]) >= 0
    assert (fields["actions"], fields["reset"], fields["dropped_stale"]) == (
        "5",
        "True",
        "0",
    )
