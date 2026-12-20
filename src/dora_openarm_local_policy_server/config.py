"""Policy-node settings: one JSON object in the ``POLICY_NODE`` environment variable.

The launcher passes the experiment file's ``policy_node`` section through
unchanged. Unknown keys and wrong types fail here, at startup.
"""

import json
import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

ENV_VAR = "POLICY_NODE"


class Config(BaseModel):
    """Everything the policy node can be told from outside."""

    # strict: "10" is not a number and "yes" is not a boolean.
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )

    # Where the model is; exactly one of the two. ``socket``: a model on this
    # machine, which reads the arrays from shared memory. ``url``: a model
    # reached by HTTP(S), which is sent them with every request.
    socket: str | None = None
    url: str | None = None
    start_timeout_sec: float = Field(600.0, gt=0)
    # ``url`` only: a request not answered within this is given up; the arm
    # goes on with what it has.
    request_timeout_sec: float = Field(10.0, gt=0)
    inference_mode: Literal["async", "stop-and-go"] = "async"
    infer_hz: float = Field(10.0, gt=0)
    # Rows executed less than this long after the model's observation are left out.
    action_skip_ms: float = Field(0.0, ge=0)
    action_window_size: int | None = Field(None, gt=0)
    # Every Nth request is logged with what was decided for it; 0: none.
    request_log_every: int = Field(1, ge=0)
    # Every Nth observation is logged with where its time went on the way to
    # the model and back; 0: none.
    transport_log_every: int = Field(20, ge=0)
    # How fast the model's rows are played: 1 as the model timed them, 0.5 at
    # half speed (the interval between rows = the model's interval / this).
    playback_rate: float = Field(1.0, gt=0)
    # aligned: every row is executed at its own time. immediate: played from arrival.
    takeover_mode: Literal["aligned", "immediate"] = "aligned"
    # Expected takeover = request sent + delay estimate + this margin.
    takeover_margin_ms: float = 10.0
    # Models with a prior, aligned only: a chunk the executor would take over later
    # than this after the expected takeover is rejected. None: only the end of the
    # running plan limits the takeover.
    rtc_takeover_tolerance_ms: float | None = Field(0.0, ge=0)
    # Models with a prior only: take the new chunk to take over this long after the
    # time its rows count from, instead of estimating it from the measured delay.
    rtc_manual_frozen_ms: float | None = Field(None, ge=0)
    # How much older than its timestamp the observation is taken to be: row 0 is
    # placed this long before the observation time. For delays nothing measures.
    observation_delay_ms: float = 0.0

    @model_validator(mode="after")
    def _one_model_address(self):
        if (self.socket is None) == (self.url is None):
            raise ValueError("name the model by exactly one of socket and url")
        if self.url is not None and not self.url.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")
        if self.url is None and "request_timeout_sec" in self.model_fields_set:
            raise ValueError("request_timeout_sec only applies to url; remove it")
        return self

    @model_validator(mode="after")
    def _stop_and_go_window(self):
        if self.inference_mode == "stop-and-go" and self.action_skip_ms != 0:
            raise ValueError("stop-and-go requires action_skip_ms = 0")
        return self


def load(environ=None):
    """Read and validate ``POLICY_NODE``; raise ``SystemExit`` with a readable message."""
    environ = os.environ if environ is None else environ
    raw = environ.get(ENV_VAR) or "{}"
    try:
        values = json.loads(raw)
        if not isinstance(values, dict):
            raise ValueError("expected a JSON object")
        return Config(**values)
    except (ValueError, ValidationError) as error:
        raise SystemExit(f"Invalid {ENV_VAR} settings: {error}") from error
