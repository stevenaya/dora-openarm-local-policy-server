"""A stand-in model that speaks protocol 5 and holds (or drifts from) the current pose.

It lets the policy node and everything downstream of it run without a real
model, and it checks every request strictly so a malformed one fails loudly.
Standalone on purpose (standard library and numpy only)::

    python fake_model.py --socket-path /dev/shm/fake.socket --prior
"""

import argparse
import contextlib
import mmap
import os
import socket
import time

import numpy as np

from dora_openarm_local_policy_server.wire import Channel, arrays

PROTOCOL = 5
_REQUEST_KEYS = {"id", "reset", "restart", "obs", "prior", "params", "meta"}
_REQUEST_REQUIRED = {"id", "reset", "restart", "obs"}
_OBS_KEYS = {"prompt", "t_ns", "images", "state", "store"}
_STORE_KEYS = {
    "path",
    "ring_size",
    "slot_count",
    "slot_size",
    "slot",
    "sequence",
    "payload_size",
}
_ARRAY_KEYS = {"dtype", "shape", "offset"}
_PARTS = [{"name": "right", "size": 8}, {"name": "left", "size": 8}]


def _exact(name, value, allowed, required=None):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(value) - allowed
    missing = (allowed if required is None else required) - set(value)
    if unknown or missing:
        raise ValueError(
            f"{name}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}"
        )


def _described(buffer, base, payload_size, item):
    """Copy out one array described by ``{dtype, shape, offset}`` in a payload."""
    dtype, shape = np.dtype(item["dtype"]), tuple(item["shape"])
    nbytes = int(np.prod(shape)) * dtype.itemsize
    if not 0 <= item["offset"] <= payload_size - nbytes:
        raise ValueError("an array lies outside the payload")
    return np.ndarray(shape, dtype, buffer, offset=base + item["offset"]).copy()


class FakeModel:
    """Validate requests and answer with a hold-still trajectory."""

    def __init__(
        self,
        *,
        hz=30.0,
        horizon=48,
        prior=False,
        origin_lag=0.0,
        offset=0.0,
        card_dt_ns=None,
        latency_ms=0.0,
        reply_dt=False,
        drift=0.0,
        fields=("qpos",),
        state_history_dt_ns=(0,),
        name="fake-hold",
    ):
        """Configure what the card declares and how slowly the model answers."""
        self.hz, self.horizon = float(hz), int(horizon)
        self.prior = bool(prior)
        self.origin_lag, self.latency_ms = float(origin_lag), float(latency_ms)
        self.reply_dt, self.name = bool(reply_dt), name
        self.offset = float(offset)
        self.card_dt_ns = None if card_dt_ns is None else list(card_dt_ns)
        if self.card_dt_ns is not None:
            self.horizon = len(self.card_dt_ns)
        self.drift = float(
            drift
        )  # added to every joint per row, to make motion visible
        # Action fields; every one but qpos is returned as the negated qpos.
        self.fields = tuple(fields)
        self.state_history_dt_ns = list(state_history_dt_ns)
        self.requests, self.resets = [], 0
        # Observation times of the requests seen since the last restart, newest first.
        self._seen = []
        self._path = self._mapping = None

    def card(self):
        """Model card: no cameras, the joint positions of both arms in and out."""
        return {
            "protocol": PROTOCOL,
            "name": self.name,
            "version": None,
            "checkpoint": None,
            "observation": {
                "images": {"cameras": [], "history_dt_ns": [0], "prepare": {}},
                "state": {
                    "fields": ["qpos"],
                    "history_dt_ns": self.state_history_dt_ns,
                    "parts": _PARTS,
                },
            },
            "action": {
                "fields": list(self.fields),
                "parts": _PARTS,
                "horizon": self.horizon,
                "hz": None if self.reply_dt or self.card_dt_ns else self.hz,
                "offset": self.offset,
                "dt_ns": self.card_dt_ns,
                "origin_lag": self.origin_lag,
            },
            "params": [],
            "capabilities": {"prior": self.prior},
        }

    def handshake(self):
        """Reply to ``{"ping": true}``."""
        return {
            "ready": True,
            "protocol": PROTOCOL,
            "card": self.card(),
            "zero_copy_input": False,
            "shm_slot_count": 3,
            "released": [],
        }

    def _array(self, store, item):
        """Read one array the request left in the ring."""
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
        base = store["slot"] * store["slot_size"]
        return _described(self._mapping, base, store["payload_size"], item)

    def _policy_now(self, request):
        """Say which observation the actions start from, like a model that lags.

        The model's "now" lies ``origin_lag`` requests back; a restart makes it
        start again from the observation at hand.
        """
        if request["restart"]:
            self._seen = []
        self._seen.insert(0, request["obs"]["t_ns"])
        del self._seen[int(np.ceil(self.origin_lag)) + 1 :]
        return self._seen[min(int(np.ceil(self.origin_lag)), len(self._seen) - 1)]

    def infer(self, request, payload=None):
        """Check one request against the protocol and return a reply.

        The observation's arrays lie in the ring ``obs.store`` names, or,
        without it, in ``payload``: the bytes that came after the message.
        """
        started = time.perf_counter()
        _exact("request", request, _REQUEST_KEYS, _REQUEST_REQUIRED)
        obs = request["obs"]
        _exact("obs", obs, _OBS_KEYS, _OBS_KEYS - {"store"})
        if type(obs["t_ns"]) is not int or obs["t_ns"] <= 0:
            raise ValueError("obs.t_ns must be a positive integer")
        store = obs.get("store")
        if store is not None:
            _exact("obs.store", store, _STORE_KEYS)
        for group in ("images", "state"):
            _exact(f"obs.{group}", obs[group], {"dt_ns", "arrays"})
            for item in obs[group]["arrays"].values():
                _exact(f"obs.{group}.arrays[]", item, _ARRAY_KEYS)
        if store is None and payload is None:
            raise ValueError("obs.store is missing and no arrays came with the request")
        if obs["images"]["arrays"]:
            raise ValueError("obs.images has cameras although the card asks for none")
        if list(obs["state"]["arrays"]) != ["qpos"]:
            raise ValueError("obs.state must hold exactly the field qpos")
        position = obs["state"]["arrays"]["qpos"]
        if store is not None:
            position = self._array(store, position)
        else:
            position = _described(payload, 0, len(payload), position)
        history = obs["state"]["dt_ns"]
        if (
            len(history) != len(position)
            or len(history) != len(self.state_history_dt_ns)
            or history[-1] != 0
            or sorted(history) != history
        ):
            raise ValueError(
                "obs.state.dt_ns must have one entry per declared row, oldest first, ending at 0"
            )
        prior = request.get("prior")
        if prior is not None:
            if not self.prior:
                raise ValueError("prior was sent although the card does not ask for it")
            if request["restart"]:
                raise ValueError("prior does not go with restart")
            _exact("prior", prior, {"dt_ns", "actions", "frozen"})
            if set(prior["actions"]) != set(self.fields) or any(
                len(rows) != len(prior["dt_ns"]) for rows in prior["actions"].values()
            ):
                raise ValueError(
                    "prior.actions must hold every action field, one row per dt_ns"
                )
        if request["reset"]:
            self.resets += 1
            self._seen = []
        self.requests.append(request)

        steps = np.arange(self.horizon, dtype=np.float32)[:, None] * self.drift
        actions = position[-1][None, :].astype(np.float32) + steps
        if prior is not None:
            rows = np.asarray(prior["actions"]["qpos"], dtype=np.float32)
            keep = min(int(prior["frozen"]), len(rows), self.horizon)
            if keep:
                # Freeze the prefix like an RTC model, then continue from its last pose.
                actions[:keep] = rows[:keep]
                actions[keep:] = rows[keep - 1] + steps[1 : self.horizon - keep + 1]
        if self.latency_ms:
            time.sleep(self.latency_ms / 1e3)
        elapsed_ms = (time.perf_counter() - started) * 1e3
        reply = {
            "id": request["id"],
            "actions": {
                name: (actions if name == "qpos" else -actions).astype(np.float32)
                for name in self.fields
            },
            "released": [] if store is None else [store["sequence"]],
            "debug": {
                "timing": {
                    "input_read_ms": 0.0,
                    "predict_ms": elapsed_ms,
                    "total_ms": elapsed_ms,
                },
                "log": {},
            },
        }
        now = self._policy_now(request)
        if self.origin_lag:
            reply["policy_now_ns"] = now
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


def serve_connection(channel, model):
    """Answer one message per request until the client disconnects."""
    try:
        while (request := channel.receive()) is not None:
            try:
                reply = (
                    model.handshake()
                    if request.get("ping")
                    else model.infer(arrays(request))
                )
            except Exception as error:  # A model must answer every request.
                reply = {"error": str(error), "released": []}
                if isinstance(request, dict):
                    if "id" in request:
                        reply["id"] = request["id"]
                    with contextlib.suppress(Exception):
                        reply["released"] = [request["obs"]["store"]["sequence"]]
            channel.send(reply)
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
                with connection, contextlib.suppress(ConnectionError, OSError):
                    serve_connection(Channel(connection), model)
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
            origin_lag=args.origin_lag,
            offset=args.offset,
            latency_ms=args.latency_ms,
            drift=args.drift,
            reply_dt=args.reply_dt,
        ),
    )


if __name__ == "__main__":
    main()
