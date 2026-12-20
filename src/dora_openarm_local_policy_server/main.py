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
from dataclasses import dataclass, field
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
    """One observation, written to the ring and waiting to be asked about."""

    metadata: dict
    written: object  # the observation as the ring writer stored it
    received_ns: int  # wall clock when the observation reached this node
    event_ns: int
    ready_ns: int
    event_period_ms: float | None
    prepare_input_ms: float
    should_log_timing: bool

    @property
    def attempt_id(self):
        """The attempt the observation was taken in."""
        return self.metadata["episode_attempt_id"]


@dataclass
class _Reader:
    """What the reader thread keeps from one observation to the next."""

    timing_every: int
    # The model's card; set once it has answered, before the first Start.
    card: object = None
    previous_observation_id: int | None = None
    last_event_ns: int | None = None
    timing_index: int = 0


@dataclass
class _Shared:
    """What the reader thread and the request loop share; guarded by the condition."""

    ready: bool = False  # the model has answered the handshake
    active: bool = False  # between Start and Stop
    # The attempt being served: Start's, then that of the observations when the
    # task changes without a Start. Whatever belongs to another one is dropped.
    attempt_id: str | None = None
    # The model parameters Start set for the episode; every request carries them.
    params: dict = field(default_factory=dict)
    latest: _PreparedRequest | None = None  # the newest observation not yet asked about
    error: BaseException | None = None
    # Ring slots that must not be overwritten: the one being asked about, and
    # those the model has not released yet, by sequence.
    in_flight_resource: tuple | None = None
    retained_resources: dict = field(default_factory=dict)
    receipts: list = field(default_factory=list)
    # The chunk the executor has not answered yet; no request is sent meanwhile.
    unanswered_chunk: str | None = None


def _start_params(metadata):
    """Read the model parameters a start command sets for its episode: a JSON object."""
    text = metadata.get("policy_params")
    if text is None:
        return {}
    try:
        params = json.loads(text)
    except (TypeError, ValueError):
        params = None
    if not isinstance(params, dict):
        raise RuntimeError("A start command's policy_params must be a JSON object")
    return params


def _format_ms(value):
    return "NA" if value is None else f"{value:.2f}ms"


def _turn_to(shared, reader, attempt_id):
    """Serve another attempt (None: none): nothing of the previous one is asked or answered."""
    shared.attempt_id = attempt_id
    shared.latest = None
    reset_execution(shared)
    reader.previous_observation_id = None


def _note_observation_id(observation, reader):
    """Remember the newest observation id; warn when it goes back within an episode.

    The observer counts up from Start to Stop, so a smaller id means it was
    restarted or its messages were reordered. The episode goes on; the id is
    recorded with the request.
    """
    observation_id = observation.field("id")[0].as_py()
    previous_id = reader.previous_observation_id
    if previous_id is not None and observation_id < previous_id:
        LOGGER.warning(
            "Observation id went back from %d to %d within one episode",
            previous_id,
            observation_id,
        )
    reader.previous_observation_id = observation_id


def _prepare_request(event, reader, shm_writer, protected_resources=()):
    received_ns = time.time_ns()
    event_ns = time.perf_counter_ns()
    event_period_ms = (
        None
        if reader.last_event_ns is None
        else (event_ns - reader.last_event_ns) / 1e6
    )
    reader.last_event_ns = event_ns
    reader.timing_index += 1

    written = shm_writer.write(
        event["value"], reader.card.state_fields, protected_resources
    )
    ready_ns = time.perf_counter_ns()

    return _PreparedRequest(
        metadata=dict(event["metadata"]),
        written=written,
        received_ns=received_ns,
        event_ns=event_ns,
        ready_ns=ready_ns,
        event_period_ms=event_period_ms,
        prepare_input_ms=(ready_ns - event_ns) / 1e6,
        should_log_timing=(
            reader.timing_every > 0 and reader.timing_index % reader.timing_every == 0
        ),
    )


def _send_actions(node, outcome):
    """Publish the chunk for the executor: one row per action, each with its time."""
    if outcome["actions"] is None:
        return False
    node.send_output(
        "actions",
        pa.StructArray.from_arrays(
            [
                pa.array(outcome["timestamps_ns"], type=pa.int64()),
                pa.StructArray.from_arrays(
                    [
                        pa.array(rows, type=pa.list_(pa.float32()))
                        for rows in outcome["actions"].values()
                    ],
                    names=list(outcome["actions"]),
                ),
            ],
            names=["timestamp_ns", "action"],
        ),
        dict(outcome["metadata"]),
    )
    return True


def _send_record(node, outcome, record_type):
    """Publish one row for the recorder: a request, or the start of a wait."""
    node.send_output(
        "record",
        pa.array([outcome["record"]], type=record_type),
        dict(outcome["record_metadata"]),
    )


def _send_observer_config(node, card, attempt_id):
    """Tell the observer what the model reads in this attempt: the cameras and both histories."""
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
        {"timestamp": time.time_ns(), "episode_attempt_id": attempt_id},
    )


def _print_local_timing(
    *,
    prepared,
    reset,
    json_request_ms,
    t_send_start_ns,
    t_request_sent_ns,
    t_response_done_ns,
    t_response_parsed_ns,
    t_loop_done_ns,
    outcome,
    request_period_ms,
    next_request_wait_ms,
):
    """Print where one observation's time went on the way to the model and back.

    ``outcome`` is None when Start or Stop came before the reply: nothing of
    it was used.
    """
    timing = (outcome or {}).get("timing") or {}
    metadata = (outcome or {}).get("metadata") or {}
    rows = (outcome or {}).get("timestamps_ns") or ()
    print(
        "[local-policy timing] "
        f"loop={(t_loop_done_ns - prepared.event_ns) / 1e6:.2f}ms "
        f"event_period={_format_ms(prepared.event_period_ms)} "
        f"request_period={_format_ms(request_period_ms)} "
        f"next_request_wait={_format_ms(next_request_wait_ms)} "
        f"event_to_send={(t_send_start_ns - prepared.event_ns) / 1e6:.2f}ms "
        f"queued={(t_send_start_ns - prepared.ready_ns) / 1e6:.2f}ms "
        f"prepare_input={prepared.prepare_input_ms:.2f}ms "
        f"payload={prepared.written.bytes_written / (1024 * 1024):.2f}MiB "
        f"json_request={json_request_ms:.2f}ms "
        f"write_flush={(t_request_sent_ns - t_send_start_ns) / 1e6:.2f}ms "
        f"response_wait={(t_response_done_ns - t_request_sent_ns) / 1e6:.2f}ms "
        f"socket_rtt={(t_response_done_ns - t_send_start_ns) / 1e6:.2f}ms "
        f"json_response={(t_response_parsed_ns - t_response_done_ns) / 1e6:.2f}ms "
        f"send_output={(t_loop_done_ns - t_response_parsed_ns) / 1e6:.2f}ms "
        f"actions={len(rows)} "
        f"reset={reset} "
        f"deadline={'yes' if 'takeover_deadline_ns' in metadata else 'no'} "
        f"dropped_stale={int(outcome is None)} "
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
    node = dora.Node()
    cond = threading.Condition()
    stopped = threading.Event()
    shared = _Shared()
    reading = _Reader(timing_every=config.transport_log_every)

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
                    attempt, params = None, {}
                    with cond:
                        if command in START_COMMANDS:
                            if not shared.ready:
                                continue
                            attempt = event["metadata"].get("episode_attempt_id")
                            if not isinstance(attempt, str) or not attempt:
                                raise RuntimeError(
                                    "A start command needs episode_attempt_id in its metadata"
                                )
                            params = _start_params(event["metadata"])
                            shared.active = True
                            # Every episode begins by telling the observer what
                            # its model reads; it sends nothing until it knows.
                            _send_observer_config(node, reading.card, attempt)
                        elif command in STOP_COMMANDS:
                            shared.active = False
                        else:
                            continue
                        _turn_to(shared, reading, attempt)
                        shared.params = params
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
                    if not shared.active:
                        continue
                    attempt = event["metadata"].get("episode_attempt_id")
                    if attempt != shared.attempt_id:
                        if attempt is None or reading.previous_observation_id is None:
                            # Left over from before Start, which names the
                            # attempt an episode begins with.
                            continue
                        # The task changed without a Start: a new episode.
                        _turn_to(shared, reading, attempt)
                    _note_observation_id(event["value"], reading)
                    latest = shared.latest
                    protected = {
                        shared.in_flight_resource,
                        latest.written.resource if latest is not None else None,
                        *shared.retained_resources.values(),
                    }

                prepared = _prepare_request(event, reading, shm_writer, protected)
                with cond:
                    if shared.active and shared.attempt_id == attempt:
                        shared.latest = prepared
                        cond.notify()
        except BaseException as exc:
            with cond:
                shared.error = exc
        finally:
            with cond:
                stopped.set()
                shared.active = False
                shared.latest = None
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
                if shared.error is not None:
                    raise shared.error
                if stopped.is_set():
                    return
                shm_writer.slot_count = handshake.shm_slot_count
                reading.card = handshake.card
                print(
                    f"Policy model: {handshake.card.name}, "
                    f"zero-copy input: {handshake.zero_copy_input}, "
                    f"SHM slots: {shm_writer.slot_count}, takeover: {session.mode}, "
                    f"prior: {handshake.card.wants_prior}",
                    flush=True,
                )
                shared.ready = True
                _send_status(node, "ready", card=handshake.card.raw)
            _run_requests(node, io, cond, shared, stopped, session)
    except Exception as exc:
        error = shared.error
        if stopped.is_set() and error is None:
            return  # Normal shutdown can interrupt connect/readline.
        error = error or exc
        _send_status(node, "error", str(error))
        raise error
    finally:
        stopped.set()
        reader.join()


def _run_requests(node, io, cond, shared, stopped, session):
    """Ask the model about the newest observation, at most ``infer_hz`` times a second."""
    last_request_sent_ns = None
    last_submit = None
    last_submit_attempt = None
    submit_interval = 1.0 / session.config.infer_hz
    while True:
        wait_start_ns = time.perf_counter_ns()
        with cond:
            while not stopped.is_set():
                delay = 0.0
                if last_submit is not None and shared.attempt_id == last_submit_attempt:
                    delay = last_submit + submit_interval - time.monotonic()
                if (
                    shared.latest is not None
                    and shared.unanswered_chunk is None
                    and delay <= 0
                ):
                    break
                cond.wait(timeout=delay if delay > 0 else None)
            if shared.error is not None:
                raise shared.error
            if stopped.is_set():
                break
            prepared = shared.latest
            shared.latest = None
            resource = prepared.written.resource
            sequence = prepared.written.store["sequence"]
            shared.in_flight_resource = resource
            shared.retained_resources[sequence] = resource
            receipts, shared.receipts = shared.receipts, []
            params = shared.params
        wait_done_ns = time.perf_counter_ns()

        session.observe_receipts(receipts)
        context = session.prepare(
            prepared.metadata, prepared.written, prepared.received_ns, params
        )
        if context is None:
            # Nothing is asked of the model for this observation; wait for the next one.
            with cond:
                unasked = session.take_unasked()
                if (
                    unasked is not None
                    and shared.active
                    and shared.attempt_id == prepared.attempt_id
                ):
                    _send_record(node, unasked, session.record_type)
                shared.retained_resources.pop(sequence, None)
                if shared.in_flight_resource == resource:
                    shared.in_flight_resource = None
            continue
        json_start_ns = time.perf_counter_ns()
        request_json = json.dumps(context.wire)
        send_start_ns = time.perf_counter_ns()
        request_period_ms = (
            None
            if last_request_sent_ns is None
            else (send_start_ns - last_request_sent_ns) / 1e6
        )
        last_submit = time.monotonic()
        last_submit_attempt = prepared.attempt_id
        io.write(request_json + "\n")
        io.flush()
        request_sent_ns = time.perf_counter_ns()
        last_request_sent_ns = request_sent_ns

        response = io.readline()
        response_done_ns = time.perf_counter_ns()
        if not response:
            raise ConnectionError("Policy server disconnected")
        received_ns = time.time_ns()
        reply = json.loads(response)
        response_parsed_ns = time.perf_counter_ns()

        # None when Start, Stop or a new attempt came before the reply.
        outcome = None
        with cond:
            # Releases still apply then, and when the model reports an error.
            for released in reply.get("released") or ():
                shared.retained_resources.pop(released, None)
            check_reply(reply, context.request_id)
            if shared.active and shared.attempt_id == prepared.attempt_id:
                outcome = session.complete(context, reply, received_ns)
                if outcome["actions"] is not None and (
                    session.gated or context.restart
                ):
                    shared.unanswered_chunk = context.request_id
                if _send_actions(node, outcome):
                    session.sent(outcome)
                _send_record(node, outcome, session.record_type)
        loop_done_ns = time.perf_counter_ns()

        with cond:
            if shared.in_flight_resource == resource:
                shared.in_flight_resource = None

        if prepared.should_log_timing:
            _print_local_timing(
                prepared=prepared,
                reset=context.reset,
                json_request_ms=(send_start_ns - json_start_ns) / 1e6,
                t_send_start_ns=send_start_ns,
                t_request_sent_ns=request_sent_ns,
                t_response_done_ns=response_done_ns,
                t_response_parsed_ns=response_parsed_ns,
                t_loop_done_ns=loop_done_ns,
                outcome=outcome,
                request_period_ms=request_period_ms,
                next_request_wait_ms=(wait_done_ns - wait_start_ns) / 1e6,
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
