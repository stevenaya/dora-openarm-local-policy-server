"""Policy-node settings: arguments ``--name``, variables ``POLICY_NAME``, or the experiment file.

Unknown keys and wrong types fail at startup.
"""

from typing import Literal

from pydantic import Field, FilePath, model_validator
from pydantic_settings import SettingsConfigDict

from .settings import NodeSettings


class Config(NodeSettings):
    """Everything the policy node can be told from outside."""

    model_config = SettingsConfigDict(env_prefix="POLICY_", allow_inf_nan=False)

    # Where the model is; exactly one of the two. ``socket``: a model on this
    # machine, which reads the arrays from shared memory. ``url``: a model
    # reached by HTTP(S), which is sent them with every request.
    socket: str | None = None
    url: str | None = None
    # An https ``url`` only: a PEM file with the certificates to trust in place of
    # the system's, such as the service's own self-signed one.
    ca_file: FilePath | None = None
    # ``url`` only: a file holding the access token the model asks for.
    token_file: FilePath | None = None
    # How long to wait for the model to become ready; null waits as long as it takes.
    start_timeout_sec: float | None = Field(None, gt=0)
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
        if self.url is None and self.token_file:
            raise ValueError("token_file only applies to url; remove it")
        if self.ca_file and not (self.url or "").startswith("https://"):
            raise ValueError("ca_file only applies to an https url; remove it")
        return self

    @model_validator(mode="after")
    def _stop_and_go_window(self):
        if self.inference_mode == "stop-and-go" and self.action_skip_ms != 0:
            raise ValueError("stop-and-go requires action_skip_ms = 0")
        return self
