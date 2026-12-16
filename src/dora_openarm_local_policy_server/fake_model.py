"""A stand-in model that speaks protocol 3 and holds (or drifts from) the current pose.

It lets the policy node and everything downstream of it run without a real
model, and it checks every request strictly so a malformed one fails loudly.
Standalone on purpose (standard library and numpy only)::

    python fake_model.py --socket-path /dev/shm/fake.socket --prior
"""

import argparse
import contextlib
import json
import mmap
import os
import socket
import time

import numpy as np

PROTOCOL = 3
_REQUEST_KEYS = {"id", "reset", "obs", "prior", "params", "meta"}
_REQUEST_REQUIRED = {"id", "reset", "obs"}
_OBS_KEYS = {"prompt", "t_ns", "history", "state_history", "arrays"}
_STORE_KEYS = {
    "path",
    "ring_size",
    "slot_count",
    "slot_size",
    "slot",
    "sequence",
    "payload_size",
}
_FIELD_KEYS = {"name", "dtype", "shape", "offset"}


def _exact(name, value, allowed, required=None):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(value) - allowed
    missing = (allowed if required is None else required) - set(value)
    if unknown or missing:
        raise ValueError(
            f"{name}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}"
        )


class FakeModel:
    """Validate requests and answer with a hold-still trajectory."""

    def __init__(
        self,
        *,
        hz=30.0,
        horizon=48,
        prior=False,
        timestamp=False,
        origin_lag=0.0,
        offset=0.0,
        card_dt_ns=None,
        latency_ms=0.0,
        reply_dt=False,
        drift=0.0,
        name="fake-hold",
    ):
        """Configure what the card declares and how slowly the model answers."""
        self.hz, self.horizon = float(hz), int(horizon)
        self.prior, self.timestamp = bool(prior), bool(timestamp)
        self.origin_lag, self.latency_ms = float(origin_lag), float(latency_ms)
        self.reply_dt, self.name = bool(reply_dt), name
        self.offset = float(offset)
        self.card_dt_ns = None if card_dt_ns is None else list(card_dt_ns)
        if self.card_dt_ns is not None:
            self.horizon = len(self.card_dt_ns)
        self.drift = float(
            drift
        )  # added to every joint per row, to make motion visible
        self.requests, self.resets = [], 0
        self._path = self._mapping = None

    def card(self):
        """Model card in the mainline layout plus the three protocol-3 declarations."""
        return {
            "protocol": PROTOCOL,
            "name": self.name,
            "version": None,
            "checkpoint": None,
            "action": {
                "horizon": self.horizon,
                "hz": None if self.reply_dt or self.card_dt_ns else self.hz,
                "offset": self.offset,
                "dt_ns": self.card_dt_ns,
                "origin_lag": self.origin_lag,
            },
            "observation": {
                "cameras": [],
                "history_delta_indices": [0],
                "history_hz": None,
                "image_size": None,
                "timestamp": self.timestamp,
            },
            "params": [],
            "capabilities": {"stop_and_go": True, "prior": self.prior},
        }

    def handshake(self):
        """Reply to ``{"ping": true}``."""
        return {
            "ready": True,
            "protocol": PROTOCOL,
            "card": self.card(),
            "input_mode": "copy",
            "shm_slot_count": 3,
            "released": [],
        }

    def _array(self, store, fields, name):
        if store["ring_size"] != store["slot_count"] * store["slot_size"]:
            raise ValueError("store: ring_size must equal slot_count * slot_size")
        if not 0 <= store["slot"] < store["slot_count"]:
            raise ValueError("store: slot out of range")
        if self._path != store["path"]:
            self.close()
            with open(store["path"], "rb") as source:
                if os.fstat(source.fileno()).st_size < store["ring_size"]:
                    raise ValueError("store: file is shorter than ring_size")
                self._mapping = mmap.mmap(
                    source.fileno(), store["ring_size"], access=mmap.ACCESS_READ
                )
            self._path = store["path"]
        field = next((item for item in fields if item["name"] == name), None)
        if field is None:
            raise ValueError(f"arrays.fields has no {name!r}")
        dtype, shape = np.dtype(field["dtype"]), tuple(field["shape"])
        nbytes = int(np.prod(shape)) * dtype.itemsize
        if not 0 <= field["offset"] <= store["payload_size"] - nbytes:
            raise ValueError(f"field {name!r} lies outside the payload")
        offset = store["slot"] * store["slot_size"] + field["offset"]
        return np.ndarray(shape, dtype, self._mapping, offset=offset).copy()

    def infer(self, request):
        """Check one request against the protocol and return a reply."""
        started = time.perf_counter()
        _exact("request", request, _REQUEST_KEYS, _REQUEST_REQUIRED)
        obs = request["obs"]
        _exact("obs", obs, _OBS_KEYS, {"prompt", "history", "arrays"})
        if self.timestamp != ("t_ns" in obs):
            raise ValueError("obs.t_ns must be sent exactly when the card asks for it")
        arrays = obs["arrays"]
        _exact("obs.arrays", arrays, {"store", "fields"})
        _exact("obs.arrays.store", arrays["store"], _STORE_KEYS)
        for field in arrays["fields"]:
            _exact("obs.arrays.fields[]", field, _FIELD_KEYS)
        position = self._array(arrays["store"], arrays["fields"], "position")
        history = obs["history"]["dt_ns"]
        if (
            len(history) != len(position)
            or history[-1] != 0
            or sorted(history) != history
        ):
            raise ValueError(
                "obs.history.dt_ns must have one entry per row, oldest first, ending at 0"
            )
        if "prior" in request:
            if not self.prior:
                raise ValueError("prior was sent although the card does not ask for it")
            _exact("prior", request["prior"], {"actions", "frozen"})
        if request["reset"]:
            self.resets += 1
        self.requests.append(request)

        steps = np.arange(self.horizon, dtype=np.float32)[:, None] * self.drift
        actions = position[-1][None, :].astype(np.float32) + steps
        prior = request.get("prior")
        if prior is not None:
            rows = np.asarray(prior["actions"], dtype=np.float32)
            keep = min(int(prior["frozen"]), len(rows), self.horizon)
            if keep:
                # Freeze the prefix like an RTC model, then continue from its last pose.
                actions[:keep] = rows[:keep]
                actions[keep:] = rows[keep - 1] + steps[1 : self.horizon - keep + 1]
        if self.latency_ms:
            time.sleep(self.latency_ms / 1e3)
        reply = {
            "id": request["id"],
            "actions": actions.tolist(),
            "released": [arrays["store"]["sequence"]],
            "debug": {"timing": {"policy_ms": (time.perf_counter() - started) * 1e3}},
        }
        if self.reply_dt:
            reply["dt_ns"] = [
                round(index * 1e9 / self.hz) for index in range(self.horizon)
            ]
        return reply

    def close(self):
        """Drop the shared-memory mapping."""
        if self._mapping is not None:
            self._mapping.close()
        self._path = self._mapping = None


def serve_connection(io, model):
    """Answer one line per request until the client disconnects."""
    try:
        for line in io:
            request = {}
            try:
                request = json.loads(line)
                reply = (
                    model.handshake() if request.get("ping") else model.infer(request)
                )
            except Exception as error:  # A model must answer every request.
                reply = {"error": str(error), "released": []}
                if isinstance(request, dict):
                    if "id" in request:
                        reply["id"] = request["id"]
                    with contextlib.suppress(Exception):
                        reply["released"] = [
                            request["obs"]["arrays"]["store"]["sequence"]
                        ]
            io.write(json.dumps(reply, allow_nan=False) + "\n")
            io.flush()
    finally:
        model.close()


def serve(socket_path, model):
    """Listen on a Unix socket and serve one connection at a time."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(socket_path))
        inode = os.stat(socket_path).st_ino
        try:
            os.chmod(socket_path, 0o600)
            server.listen(1)
            print(f"fake model listening on {socket_path}", flush=True)
            while True:
                connection, _ = server.accept()
                with connection, connection.makefile("rw", encoding="utf-8") as io:
                    with contextlib.suppress(ConnectionError, OSError):
                        serve_connection(io, model)
        finally:
            with contextlib.suppress(FileNotFoundError):
                if os.stat(socket_path).st_ino == inode:
                    os.unlink(socket_path)


def main():
    """Run the stand-in model."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket-path", required=True)
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument(
        "--prior", action="store_true", help="ask for the previous trajectory"
    )
    parser.add_argument(
        "--timestamp", action="store_true", help="ask for the observation time"
    )
    parser.add_argument("--origin-lag", type=float, default=0.0)
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="first row's offset from the observation, in row intervals",
    )
    parser.add_argument("--latency-ms", type=float, default=0.0)
    parser.add_argument(
        "--drift", type=float, default=0.0, help="radians added per row"
    )
    parser.add_argument(
        "--reply-dt",
        action="store_true",
        help="reply with dt_ns instead of declaring hz",
    )
    args = parser.parse_args()
    serve(
        args.socket_path,
        FakeModel(
            hz=args.hz,
            horizon=args.horizon,
            prior=args.prior,
            timestamp=args.timestamp,
            origin_lag=args.origin_lag,
            offset=args.offset,
            latency_ms=args.latency_ms,
            drift=args.drift,
            reply_dt=args.reply_dt,
        ),
    )


if __name__ == "__main__":
    main()
