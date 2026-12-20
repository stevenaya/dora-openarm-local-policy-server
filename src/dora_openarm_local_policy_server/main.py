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

"""Node to communicate with a local policy server."""

import contextlib
from dataclasses import dataclass
import dora
import json
import logging
import pyarrow as pa
import socket
import tempfile
import threading
import time

from dora_openarm_local_policy_server.shm_ring import (
    SHM_RING_TRANSPORT,
    SharedMemoryRingWriter,
)
from dora_openarm_local_policy_server import config as node_config
from dora_openarm_local_policy_server.protocol import check_reply, parse_handshake
from dora_openarm_local_policy_server.session import Session
from dora_openarm_local_policy_server.execution import accept_receipt, reset_execution


LOGGER = logging.getLogger(__name__)

START_COMMANDS = {"start"}
STOP_COMMANDS = {"stop", "intervene", "quit"}


OBSERVER_CONFIG_TYPE = pa.struct(
    [
        ("cameras", pa.list_(pa.string())),
        ("image_history_dt_ns", pa.list_(pa.int64())),
        ("state_history_dt_ns", pa.list_(pa.int64())),
    ]
)


@dataclass
class _PreparedRequest:
    metadata: dict
    written: object  # the observation as the ring writer stored it
    received_ns: int  # wall clock when the observation reached this node
    event_ns: int
    ready_ns: int
    event_period_ms: float | None
    prepare_input_ms: float
    json_request_ms: float
    reset: bool
    generation: int
    should_log_timing: bool
    transport: str = SHM_RING_TRANSPORT
    resource: tuple | None = None
    payload_bytes: int = 0


def _format_ms(value):
    return "NA" if value is None else f"{value:.2f}ms"


def _new_prepare_state():
    return {
        "previous_observation_id": None,
        "last_event_ns": None,
        "timing_index": 0,
        "generation": 0,
    }


def _start_episode(state):
    state["generation"] += 1
    state["previous_observation_id"] = None
    return state["generation"]


def _note_observation_id(observation, state):
    """Remember the newest observation id; warn when it goes back within an episode.

    The observer counts up from Start to Stop, so a smaller id means it was
    restarted or its messages were reordered. The episode goes on; the id is
    recorded with the request.
    """
    observation_id = observation.field("id")[0].as_py()
    previous_id = state["previous_observation_id"]
    if previous_id is not None and observation_id < previous_id:
        LOGGER.warning(
            "Observation id went back from %d to %d within one episode",
            previous_id,
            observation_id,
        )
    state["previous_observation_id"] = observation_id


def _prepare_request(
    event,
    state,
    shm_writer,
    generation,
    protected_resources=(),
):
    received_ns = time.time_ns()
    event_ns = time.perf_counter_ns()
    event_period_ms = (
        None
        if state["last_event_ns"] is None
        else (event_ns - state["last_event_ns"]) / 1e6
    )
    state["last_event_ns"] = event_ns
    state["timing_index"] += 1

    prepare_start_ns = time.perf_counter_ns()
    result = shm_writer.write(
        event["value"], state["state_fields"], protected_resources
    )
    resource, payload_bytes = result.resource, result.bytes_written
    ready_ns = time.perf_counter_ns()

    return _PreparedRequest(
        metadata=dict(event["metadata"]),
        written=result,
        received_ns=received_ns,
        event_ns=event_ns,
        ready_ns=ready_ns,
        event_period_ms=event_period_ms,
        prepare_input_ms=(ready_ns - prepare_start_ns) / 1e6,
        json_request_ms=0.0,
        reset=False,
        generation=generation,
        should_log_timing=(
            state["timing_every"] > 0
            and state["timing_index"] % state["timing_every"] == 0
        ),
        resource=resource,
        payload_bytes=payload_bytes,
    )


def _serialize_request(prepared, context):
    start_ns = time.perf_counter_ns()
    prepared.reset = context.reset
    request_json = json.dumps(context.wire)
    prepared.json_request_ms = (time.perf_counter_ns() - start_ns) / 1e6
    return request_json


def _send_actions(node, actions):
    """Publish the chunk for the executor: one row per action, each with its time."""
    if actions["actions"] is None:
        return False
    node.send_output(
        "actions",
        pa.StructArray.from_arrays(
            [
                pa.array(actions["timestamps_ns"], type=pa.int64()),
                pa.StructArray.from_arrays(
                    [
                        pa.array(rows, type=pa.list_(pa.float32()))
                        for rows in actions["actions"].values()
                    ],
                    names=list(actions["actions"]),
                ),
            ],
            names=["timestamp_ns", "action"],
        ),
        dict(actions["metadata"]),
    )
    return True


def _send_record(node, actions, record_type):
    """Publish one row for the recorder: a request, or the start of a wait."""
    node.send_output(
        "record",
        pa.array([actions["record"]], type=record_type),
        dict(actions["record_metadata"]),
    )


def _send_observer_config(node, card):
    """Tell the observer what the model reads: the cameras and both histories."""
    node.send_output(
        "observer_config",
        pa.array(
            [
                {
                    "cameras": None if card.cameras is None else list(card.cameras),
                    "image_history_dt_ns": list(card.image_history_dt_ns),
                    "state_history_dt_ns": list(card.state_history_dt_ns),
                }
            ],
            type=OBSERVER_CONFIG_TYPE,
        ),
        {"timestamp": time.time_ns()},
    )


def _print_local_timing(
    *,
    mode,
    prepared,
    t_send_start_ns,
    t_request_sent_ns,
    t_response_done_ns,
    t_response_parsed_ns,
    t_loop_done_ns,
    actions,
    request_period_ms=None,
    next_request_wait_ms=None,
    dropped_stale=False,
):
    timing = actions.get("timing") or {}
    metadata = actions.get("metadata") or {}
    rows = actions.get("timestamps_ns") or ()
    print(
        "[local-policy timing] "
        f"mode={mode} "
        f"transport={prepared.transport} "
        f"loop={(t_loop_done_ns - prepared.event_ns) / 1e6:.2f}ms "
        f"event_period={_format_ms(prepared.event_period_ms)} "
        f"request_period={_format_ms(request_period_ms)} "
        f"next_request_wait={_format_ms(next_request_wait_ms)} "
        f"event_to_send={(t_send_start_ns - prepared.event_ns) / 1e6:.2f}ms "
        f"queued={(t_send_start_ns - prepared.ready_ns) / 1e6:.2f}ms "
        f"prepare_input={prepared.prepare_input_ms:.2f}ms "
        f"payload={prepared.payload_bytes / (1024 * 1024):.2f}MiB "
        f"json_request={prepared.json_request_ms:.2f}ms "
        f"write_flush={(t_request_sent_ns - t_send_start_ns) / 1e6:.2f}ms "
        f"response_wait={(t_response_done_ns - t_request_sent_ns) / 1e6:.2f}ms "
        f"socket_rtt={(t_response_done_ns - t_send_start_ns) / 1e6:.2f}ms "
        f"json_response={(t_response_parsed_ns - t_response_done_ns) / 1e6:.2f}ms "
        f"send_output={(t_loop_done_ns - t_response_parsed_ns) / 1e6:.2f}ms "
        f"actions={len(rows)} "
        f"reset={prepared.reset} "
        f"deadline={'yes' if 'takeover_deadline_ns' in metadata else 'no'} "
        f"dropped_stale={int(dropped_stale)} "
        f"policy_input_read={_format_ms(timing.get('input_read_ms'))} "
        f"policy_predict={_format_ms(timing.get('predict_ms'))} "
        f"policy_total={_format_ms(timing.get('total_ms'))}",
        flush=True,
    )


def _send_status(node, value, message="", card=None):
    metadata = {"timestamp": time.time_ns(), "message": message}
    if card is not None:
        # The model card as the model sent it, for whoever records the run.
        metadata["model_card"] = json.dumps(card, separators=(",", ":"))
    node.send_output("status", pa.array([value]), metadata)


@contextlib.contextmanager
def _connect_ready(sock, path, timeout, stopped):
    """Wait for warmup and handshake on the connection used for inference."""
    deadline = time.monotonic() + timeout
    while not stopped.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Policy startup timed out after {timeout}s: {path}")
        sock.settimeout(remaining)
        try:
            sock.connect(path)
            break
        except (FileNotFoundError, ConnectionRefusedError):
            stopped.wait(min(0.1, remaining))
    else:
        raise InterruptedError("Policy startup cancelled")
    with sock.makefile("rw") as io:
        io.write('{"ping": true}\n')
        io.flush()
        response = io.readline()
        if not response:
            raise ConnectionError("Policy server closed the readiness handshake")
        handshake = parse_handshake(json.loads(response))
        sock.settimeout(None)
        yield io, handshake


def _main_dora(sock, *, config, shm_writer):
    state = _new_prepare_state()
    state["timing_every"] = config.transport_log_every
    node = dora.Node()
    cond = threading.Condition()
    stopped = threading.Event()
    shared = {
        "latest": None,
        "error": None,
        "in_flight_resource": None,
        "retained_resources": {},
        "active": False,
        "ready": False,
        "generation": 0,
        "receipts": [],
        "attempt_id": None,
        "waiting_chunk": None,
    }

    def reader_loop():
        try:
            while not stopped.is_set():
                event = node.next(timeout=0.1)
                if event is None or event["type"] == "STOP":
                    break
                if event["type"] == "ERROR":
                    if str(event["error"]).startswith("Timeout"):
                        continue
                    raise RuntimeError(event["error"])
                if event["type"] == "INPUT_CLOSED" and event["id"] == "observation":
                    break
                if event["type"] != "INPUT":
                    continue

                event_id = event["id"]
                if event_id == "command":
                    command = event["value"][0].as_py()
                    with cond:
                        if command in START_COMMANDS:
                            if not shared["ready"]:
                                continue
                            shared["generation"] = _start_episode(state)
                            shared["active"] = True
                            shared["latest"] = None
                        elif command in STOP_COMMANDS:
                            shared["active"] = False
                            shared["latest"] = None
                        else:
                            continue
                        reset_execution(shared)
                        shared["attempt_id"] = event["metadata"].get(
                            "episode_attempt_id"
                        )
                        cond.notify_all()
                    continue

                if event_id == "receipt":
                    with cond:
                        accept_receipt(shared, event)
                        cond.notify_all()
                    continue

                if event_id != "observation":
                    continue
                with cond:
                    if not shared["active"]:
                        continue
                    attempt = event["metadata"].get("episode_attempt_id")
                    # Start fences the first observation, not all later task attempts.
                    if (
                        state["previous_observation_id"] is None
                        and shared["attempt_id"] is not None
                        and attempt != shared["attempt_id"]
                    ):
                        continue
                    if (
                        attempt is not None
                        and shared["attempt_id"] is not None
                        and attempt != shared["attempt_id"]
                    ):
                        _start_episode(state)
                    if attempt is not None:
                        shared["attempt_id"] = attempt
                    generation = state["generation"]
                    _note_observation_id(event["value"], state)
                    if shared["generation"] != generation:
                        shared["latest"] = None
                        reset_execution(shared)
                    shared["generation"] = generation
                    latest = shared["latest"]
                    protected = {
                        shared["in_flight_resource"],
                        latest.resource if latest is not None else None,
                        *shared["retained_resources"].values(),
                    }

                prepared = _prepare_request(
                    event,
                    state,
                    shm_writer,
                    generation,
                    protected,
                )
                with cond:
                    if shared["active"] and shared["generation"] == generation:
                        shared["latest"] = prepared
                        cond.notify()
        except BaseException as exc:
            with cond:
                shared["error"] = exc
        finally:
            with cond:
                stopped.set()
                shared["active"] = False
                shared["latest"] = None
                cond.notify_all()
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    reader = threading.Thread(
        target=reader_loop,
        name="local-policy-observation-reader",
        daemon=True,
    )
    _send_status(node, "loading")
    reader.start()
    try:
        with _connect_ready(sock, config.socket, config.start_timeout_sec, stopped) as (
            io,
            handshake,
        ):
            session = Session(config, handshake.card)
            with cond:
                if shared["error"] is not None:
                    raise shared["error"]
                if stopped.is_set():
                    return
                shm_writer.slot_count = handshake.shm_slot_count
                state["state_fields"] = handshake.card.state_fields
                print(
                    f"Policy model: {handshake.card.name}, "
                    f"zero-copy input: {handshake.zero_copy_input}, "
                    f"SHM slots: {shm_writer.slot_count}, takeover: {session.mode}, "
                    f"prior: {handshake.card.wants_prior}",
                    flush=True,
                )
                shared["ready"] = True
                # The observer sends nothing until it knows what the model reads.
                _send_observer_config(node, handshake.card)
                _send_status(node, "ready", card=handshake.card.raw)
            _run_requests(
                node, io, cond, shared, stopped, session, infer_hz=config.infer_hz
            )
    except Exception as exc:
        error = shared["error"]
        if stopped.is_set() and error is None:
            return  # Normal shutdown can interrupt connect/readline.
        error = error or exc
        _send_status(node, "error", str(error))
        raise error
    finally:
        stopped.set()
        reader.join()


def _run_requests(node, io, cond, shared, stopped, session, *, infer_hz=10.0):
    last_request_sent_ns = None
    last_submit = None
    last_submit_generation = None
    submit_interval = 1.0 / infer_hz
    while True:
        wait_start_ns = time.perf_counter_ns()
        with cond:
            while not stopped.is_set():
                delay = 0.0
                if (
                    last_submit is not None
                    and shared["generation"] == last_submit_generation
                ):
                    delay = last_submit + submit_interval - time.monotonic()
                if (
                    shared["latest"] is not None
                    and shared.get("waiting_chunk") is None
                    and delay <= 0
                ):
                    break
                cond.wait(timeout=delay if delay > 0 else None)
            if shared["error"] is not None:
                raise shared["error"]
            if stopped.is_set():
                break
            prepared = shared["latest"]
            shared["latest"] = None
            shared["in_flight_resource"] = prepared.resource
            sequence = prepared.written.store["sequence"]
            shared["retained_resources"][sequence] = prepared.resource
            receipts, shared["receipts"] = shared["receipts"], []
        wait_done_ns = time.perf_counter_ns()

        session.observe_receipts(receipts)
        context = session.prepare(
            prepared.generation,
            prepared.metadata,
            prepared.written,
            prepared.received_ns,
        )
        if context is None:
            # Nothing is asked of the model for this observation; wait for the next one.
            with cond:
                unasked = session.take_unasked()
                if (
                    unasked is not None
                    and shared["active"]
                    and shared["generation"] == prepared.generation
                ):
                    _send_record(node, unasked, session.record_type)
                shared["retained_resources"].pop(sequence, None)
                if shared["in_flight_resource"] == prepared.resource:
                    shared["in_flight_resource"] = None
            continue
        request_json = _serialize_request(prepared, context)
        send_start_ns = time.perf_counter_ns()
        request_period_ms = (
            None
            if last_request_sent_ns is None
            else (send_start_ns - last_request_sent_ns) / 1e6
        )
        last_submit = time.monotonic()
        last_submit_generation = prepared.generation
        io.write(request_json + "\n")
        io.flush()
        request_sent_ns = time.perf_counter_ns()
        last_request_sent_ns = request_sent_ns

        response = io.readline()
        response_done_ns = time.perf_counter_ns()
        if not response:
            raise ConnectionError("Policy server disconnected")
        received_ns = time.time_ns()
        result = json.loads(response)
        response_parsed_ns = time.perf_counter_ns()

        with cond:
            # Releases still apply when Start/Stop or a task change discards the actions,
            # and when the model reports an error.
            for sequence in result.get("released") or ():
                shared["retained_resources"].pop(sequence, None)
            check_reply(result, context.request_id)
            dropped_stale = (
                not shared["active"] or shared["generation"] != prepared.generation
            )
            actions = {"timing": (result.get("debug") or {}).get("timing", {})}
            if not dropped_stale:
                actions = session.complete(context, result, received_ns)
                if actions["actions"] is not None and (
                    session.gated or context.restart
                ):
                    # No request while the executor has not answered this chunk.
                    shared["waiting_chunk"] = context.request_id
                if _send_actions(node, actions):
                    session.sent(actions)
                _send_record(node, actions, session.record_type)
        loop_done_ns = time.perf_counter_ns()

        with cond:
            if shared["in_flight_resource"] == prepared.resource:
                shared["in_flight_resource"] = None

        if prepared.should_log_timing:
            _print_local_timing(
                mode="latest",
                prepared=prepared,
                t_send_start_ns=send_start_ns,
                t_request_sent_ns=request_sent_ns,
                t_response_done_ns=response_done_ns,
                t_response_parsed_ns=response_parsed_ns,
                t_loop_done_ns=loop_done_ns,
                actions=actions,
                request_period_ms=request_period_ms,
                next_request_wait_ms=(wait_done_ns - wait_start_ns) / 1e6,
                dropped_stale=dropped_stale,
            )


def main():
    """Communicate with a local policy server."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = node_config.load()

    with tempfile.TemporaryDirectory(
        prefix="dora-openarm-local-policy-server", dir="/dev/shm"
    ) as shared_dir:
        shm_writer = SharedMemoryRingWriter(shared_dir)
        print(f"Local policy input transport: {SHM_RING_TRANSPORT}", flush=True)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                _main_dora(sock, config=config, shm_writer=shm_writer)
        finally:
            shm_writer.close()


if __name__ == "__main__":
    main()
