"""Wire messages between the policy node and a model: protocol 3.

Transport is unchanged: one long-lived Unix socket, one JSON object per line,
one request in flight; arrays live in the shared-memory ring.
"""

import math
from dataclasses import dataclass, field

PROTOCOL = 3


@dataclass(frozen=True)
class Card:
    """The parts of the model card the node acts on."""

    name: str = "policy"
    action_hz: float | None = None
    horizon: int | None = None
    # Evenly spaced rows: row 0 lies ``offset`` intervals after the observation.
    offset: float = 0.0
    # Unevenly spaced rows: every row's time relative to the observation.
    dt_ns: tuple | None = None
    origin_lag: float = 0.0
    wants_prior: bool = False
    wants_timestamp: bool = False
    params: tuple = ()
    raw: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Handshake:
    """A ready model's reply to ``{"ping": true}``."""

    card: Card
    input_mode: str
    shm_slot_count: int
    released: tuple
    raw: dict = field(default_factory=dict, compare=False)


def parse_card(raw):
    """Validate the declarations the node depends on."""
    if not isinstance(raw, dict):
        raise RuntimeError("Policy server handshake has no model card")
    action = raw.get("action") or {}
    observation = raw.get("observation") or {}
    capabilities = raw.get("capabilities") or {}
    hz = action.get("hz")
    if hz is not None and not float(hz) > 0:
        raise RuntimeError("Model card action.hz must be positive")
    horizon = action.get("horizon")
    offset = float(action.get("offset") or 0.0)
    if not math.isfinite(offset):
        raise RuntimeError("Model card action.offset must be finite")
    dt_ns = action.get("dt_ns")
    if dt_ns is not None:
        if hz is not None or offset:
            raise RuntimeError(
                "Model card declares action.dt_ns; action.hz and action.offset do not go with it"
            )
        dt_ns = tuple(int(value) for value in dt_ns)
        if not dt_ns or any(b <= a for a, b in zip(dt_ns, dt_ns[1:])):
            raise RuntimeError("Model card action.dt_ns must be strictly increasing")
        if horizon is not None and int(horizon) != len(dt_ns):
            raise RuntimeError("Model card action.horizon differs from the length of action.dt_ns")
        horizon = len(dt_ns)
    elif hz is not None:
        if horizon is None or int(horizon) <= 0:
            raise RuntimeError("Model card action.hz needs a positive action.horizon")
    elif offset:
        raise RuntimeError("Model card action.offset needs action.hz")
    lag = float(action.get("origin_lag") or 0.0)
    if not 0.0 <= lag <= 1.0:
        raise RuntimeError("Model card action.origin_lag must be within [0, 1]")
    wants_prior = bool(capabilities.get("prior"))
    if wants_prior and hz is None and dt_ns is None:
        raise RuntimeError(
            "A model that asks for prior must declare action.hz or action.dt_ns in its card"
        )
    return Card(
        name=str(raw.get("name") or "policy"),
        action_hz=None if hz is None else float(hz),
        horizon=None if horizon is None else int(horizon),
        offset=offset,
        dt_ns=dt_ns,
        origin_lag=lag,
        wants_prior=wants_prior,
        wants_timestamp=bool(observation.get("timestamp")),
        params=tuple(str(item["name"]) for item in raw.get("params") or ()),
        raw=raw,
    )


def parse_handshake(reply):
    """Check readiness and the protocol number, then read the card."""
    if reply.get("ready") is not True:
        raise RuntimeError(
            reply.get("error") or "Policy server did not acknowledge ready"
        )
    protocol = reply.get("protocol")
    if protocol != PROTOCOL:
        raise RuntimeError(
            f"Policy server speaks protocol {protocol!r}; this node requires {PROTOCOL}"
        )
    return Handshake(
        card=parse_card(reply.get("card")),
        input_mode=str(reply["input_mode"]),
        shm_slot_count=int(reply["shm_slot_count"]),
        released=tuple(reply.get("released") or ()),
        raw=reply,
    )


def history_dt_ns(timestamps, current_ns, name):
    """Row times relative to the current frame; rows run oldest to newest, last is current."""
    values = [int(value) - int(current_ns) for value in timestamps]
    if not values or values[-1] != 0 or any(b < a for a, b in zip(values, values[1:])):
        raise ValueError(
            f"Observation {name} must run oldest to newest and end at the current frame"
        )
    return values


def build_request(
    *,
    request_id,
    reset,
    prompt,
    observation_ns,
    history,
    state_history,
    store,
    fields,
    card,
    prior=None,
    frozen=0,
    params=None,
    meta=None,
):
    """Assemble one inference request."""
    obs = {"prompt": prompt}
    if card.wants_timestamp:
        obs["t_ns"] = int(observation_ns)
    obs["history"] = {"dt_ns": history}
    if state_history is not None:
        obs["state_history"] = {"dt_ns": state_history}
    obs["arrays"] = {"store": store, "fields": fields}
    request = {"id": request_id, "reset": bool(reset), "obs": obs}
    if prior is not None:
        request["prior"] = {"actions": prior, "frozen": int(frozen)}
    if params:
        request["params"] = params
    if meta:
        request["meta"] = meta
    return request


def check_reply(reply, request_id):
    """Raise the model's own error text, or reject a reply to a different request."""
    if reply.get("error"):
        raise RuntimeError(str(reply["error"]))
    if reply.get("id") != request_id:
        raise RuntimeError(
            f"Policy server replied to request {reply.get('id')!r}, expected {request_id!r}"
        )
