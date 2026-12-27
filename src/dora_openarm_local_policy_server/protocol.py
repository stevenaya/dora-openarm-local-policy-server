"""Wire messages between the policy node and a model: protocol 5.

Transport is unchanged: one long-lived Unix socket, one JSON object per line,
one request in flight; image and state arrays live in the shared-memory ring.
"""

import math

import numpy as np
from dataclasses import dataclass, field

PROTOCOL = 5
# What the runtime measures for every model alike, in milliseconds.
TIMING_KEYS = ("input_read_ms", "predict_ms", "total_ms")


@dataclass(frozen=True)
class Card:
    """The parts of the model card the node acts on."""

    name: str = "policy"
    # What the model reads.
    cameras: tuple | None = None  # None: every camera
    image_history_dt_ns: tuple = (0,)
    # Camera -> how the observer makes its images, the fields of PREPARE.
    prepare: dict = field(default_factory=dict)
    state_fields: tuple = ("qpos",)
    state_history_dt_ns: tuple = (0,)
    state_parts: tuple = (("right", 8), ("left", 8))
    # What it returns.
    action_fields: tuple = ("qpos",)
    action_parts: tuple = (("right", 8), ("left", 8))
    action_hz: float | None = None
    horizon: int | None = None
    # Evenly spaced rows: row 0 lies ``offset`` intervals after the observation.
    offset: float = 0.0
    # Unevenly spaced rows: every row's time relative to the observation.
    dt_ns: tuple | None = None
    origin_lag: float = 0.0
    wants_prior: bool = False
    raw: dict = field(default_factory=dict, compare=False)

    @property
    def action_width(self):
        """Values per row of every action field."""
        return sum(size for _, size in self.action_parts)


@dataclass(frozen=True)
class Handshake:
    """A ready model's reply to ``{"ping": true}``."""

    card: Card
    zero_copy_input: bool
    shm_slot_count: int


def _history(name, values):
    times = tuple(values) if isinstance(values, list) else ()
    if (
        not times
        or any(type(value) is not int for value in times)
        or times[-1] != 0
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        raise RuntimeError(
            f"Model card {name} must be integer nanoseconds that increase and end at 0"
        )
    return times


def _names(name, values):
    names = tuple(values) if isinstance(values, list) else None
    if (
        names is None
        or any(not isinstance(item, str) or not item for item in names)
        or len(set(names)) != len(names)
    ):
        raise RuntimeError(f"Model card {name} must be a list of distinct names")
    return names


def _parts(name, values):
    try:
        parts = tuple((str(item["name"]), int(item["size"])) for item in values)
    except (KeyError, TypeError, ValueError):
        parts = ()
    if not parts or any(size < 1 for _, size in parts):
        raise RuntimeError(f"Model card {name} must list its parts as {{name, size}}")
    return parts


# What the card says of a camera's images; None leaves a step out.
PREPARE = ("source", "crop", "size", "interpolation", "encoding", "jpeg_quality")
# OpenCV resize algorithms the observer applies, and what it can send.
INTERPOLATIONS = ("area", "linear")
ENCODINGS = ("rgb8", "jpeg")


def _ints(name, values, count):
    if (
        not isinstance(values, list)
        or len(values) != count
        or any(type(value) is not int for value in values)
    ):
        raise RuntimeError(f"Model card {name} must be {count} integers")
    return values


def _prepare(raw, cameras):
    """Read ``observation.images.prepare``: camera -> how its images are made."""
    if not isinstance(raw, dict):
        raise RuntimeError(
            "Model card observation.images.prepare must map cameras to how their images are made"
        )
    prepare = {}
    for camera, item in raw.items():
        name = f"observation.images.prepare.{camera}"
        if not isinstance(camera, str) or (
            cameras is not None and camera not in cameras
        ):
            raise RuntimeError(
                f"Model card {name}: the model does not read this camera"
            )
        if not isinstance(item, dict) or set(item) != set(PREPARE):
            raise RuntimeError(
                f"Model card {name} must have exactly {', '.join(PREPARE)}"
            )
        source, crop = item["source"], item["crop"]
        for key in ("source", "size"):
            if item[key] is not None and min(_ints(f"{name}.{key}", item[key], 2)) < 1:
                raise RuntimeError(f"Model card {name}.{key} must be positive")
        if crop is not None:
            if source is None:
                raise RuntimeError(f"Model card {name}.crop needs source")
            (width, height), (x0, y0, x1, y1) = source, _ints(f"{name}.crop", crop, 4)
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise RuntimeError(f"Model card {name}.crop must lie within the source")
        for key, known in (("interpolation", INTERPOLATIONS), ("encoding", ENCODINGS)):
            if item[key] not in known:
                raise RuntimeError(
                    f"Model card {name}.{key} must be one of {list(known)}"
                )
        quality = item["jpeg_quality"]
        if quality is not None and (
            item["encoding"] != "jpeg"
            or type(quality) is not int
            or not 0 <= quality <= 100
        ):
            raise RuntimeError(
                f"Model card {name}.jpeg_quality must be 0 to 100, for jpeg only"
            )
        prepare[camera] = {key: item[key] for key in PREPARE}
    return prepare


def parse_card(raw):
    """Validate the declarations the node depends on."""
    if not isinstance(raw, dict):
        raise RuntimeError("Policy server handshake has no model card")
    action = raw.get("action") or {}
    observation = raw.get("observation") or {}
    images = observation.get("images") or {}
    state = observation.get("state") or {}
    capabilities = raw.get("capabilities") or {}

    cameras = images.get("cameras")
    if cameras is not None:
        cameras = _names("observation.images.cameras", cameras)
    state_fields = _names("observation.state.fields", state.get("fields"))
    if not state_fields:
        raise RuntimeError("Model card observation.state.fields must not be empty")
    action_fields = _names("action.fields", action.get("fields"))
    if "qpos" not in action_fields:
        # The executor commands the arms from qpos and from nothing else.
        raise RuntimeError("Model card action.fields must include qpos")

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
            raise RuntimeError(
                "Model card action.horizon differs from the length of action.dt_ns"
            )
        horizon = len(dt_ns)
    elif hz is not None:
        if horizon is None or int(horizon) <= 0:
            raise RuntimeError("Model card action.hz needs a positive action.horizon")
    elif offset:
        raise RuntimeError("Model card action.offset needs action.hz")
    lag = float(action.get("origin_lag") or 0.0)
    if not (math.isfinite(lag) and lag >= 0):
        raise RuntimeError("Model card action.origin_lag must not be negative")
    wants_prior = bool(capabilities.get("prior"))
    if wants_prior and hz is None and dt_ns is None:
        raise RuntimeError(
            "A model that asks for prior must declare action.hz or action.dt_ns in its card"
        )
    return Card(
        name=str(raw.get("name") or "policy"),
        cameras=cameras,
        image_history_dt_ns=_history(
            "observation.images.history_dt_ns", images.get("history_dt_ns")
        ),
        prepare=_prepare(images.get("prepare"), cameras),
        state_fields=state_fields,
        state_history_dt_ns=_history(
            "observation.state.history_dt_ns", state.get("history_dt_ns")
        ),
        state_parts=_parts("observation.state.parts", state.get("parts")),
        action_fields=action_fields,
        action_parts=_parts("action.parts", action.get("parts")),
        action_hz=None if hz is None else float(hz),
        horizon=None if horizon is None else int(horizon),
        offset=offset,
        dt_ns=dt_ns,
        origin_lag=lag,
        wants_prior=wants_prior,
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
    if type(reply.get("zero_copy_input")) is not bool:
        raise RuntimeError(
            "Policy server handshake needs zero_copy_input as true or false"
        )
    return Handshake(
        card=parse_card(reply.get("card")),
        zero_copy_input=reply["zero_copy_input"],
        shm_slot_count=int(reply["shm_slot_count"]),
    )


def history_dt_ns(timestamps, current_ns, name):
    """Row times relative to the observation; rows run oldest to newest, last is current."""
    values = [int(value) - int(current_ns) for value in timestamps]
    if not values or values[-1] != 0 or any(b < a for a, b in zip(values, values[1:])):
        raise ValueError(
            f"Observation {name} rows must run oldest to newest and end at the observation time"
        )
    return values


def build_request(
    *,
    request_id,
    reset,
    restart,
    prompt,
    observation_ns,
    images,
    state,
    store,
    prior=None,
    params=None,
    meta=None,
):
    """Assemble one inference request.

    ``images`` and ``state`` are ``{"dt_ns": [...], "arrays": [...]}``: the
    time of every row relative to the observation, and where each named array
    lies in the ring slot ``store`` points at. ``prior`` is
    ``{"dt_ns", "actions": {field: float32 rows}, "frozen"}``, in the message.
    """
    request = {
        "id": request_id,
        "reset": bool(reset),
        "restart": bool(restart),
        "obs": {
            "prompt": prompt,
            "t_ns": int(observation_ns),
            "images": images,
            "state": state,
            "store": store,
        },
    }
    if prior is not None:
        request["prior"] = prior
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


def reply_actions(reply, card):
    """Return the reply's actions as ``{field: rows}``, or None when it has none.

    Every field the card declares has to be there, with the same number of
    rows and the card's width.
    """
    actions = reply.get("actions")
    if actions is None:
        return None
    if not isinstance(actions, dict) or set(actions) != set(card.action_fields):
        raise ValueError(
            f"Reply actions must have the fields {list(card.action_fields)} of the model card"
        )
    shape = (len(actions["qpos"]), card.action_width)
    for name, value in actions.items():
        if (
            not isinstance(value, np.ndarray)
            or value.dtype != np.float32
            or value.shape != shape
            or not len(value)
        ):
            raise ValueError(
                f"Reply actions.{name} must be float32, {shape[0]} rows of {shape[1]} values"
            )
        if not np.isfinite(value).all():
            # Nothing after this checks it: the value would be commanded.
            raise ValueError(f"Reply actions.{name} must hold finite values only")
    # Plain rows from here on: they are sliced, recorded and sent on as lists.
    return {name: actions[name].tolist() for name in card.action_fields}


def reply_timing(reply):
    """Return the runtime's three timings; a reply has exactly these."""
    timing = (reply.get("debug") or {}).get("timing")
    if not isinstance(timing, dict) or set(timing) != set(TIMING_KEYS):
        raise ValueError(f"Reply debug.timing must have exactly {list(TIMING_KEYS)}")
    return {key: float(timing[key]) for key in TIMING_KEYS}
