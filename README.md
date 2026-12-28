# dora-openarm-local-policy-server

A [Dora](https://dora-rs.ai/) node between the observer, a policy model and the
actions executor on OpenArm: it asks the model about the newest observation,
decides when and how the answer takes over from the trajectory being executed,
and hands the rows to play to the executor. The model is a separate process,
reached over a Unix socket or HTTP(S); it only predicts.

## Usage

```yaml
- id: policy-server
  path: dora-openarm-local-policy-server
  inputs:
    observation:
      source: observer/observation
      queue_size: 1
    command:
      source: evaluation-ui/arm_command
      queue_size: 20
    receipt:
      source: actions-executor/receipt
      queue_size: 20
  outputs:
    - actions
    - record
    - observer_config
    - status
  args: --socket /dev/shm/policy.socket --infer-hz 10
```

## What it does

- **The model.** At startup the node waits for the model's handshake and reads
  its card: which cameras, state fields and history it reads, what its actions
  are made of and when each row is meant. It publishes `ready` with the card.
  For a model on this machine (`socket`) observations stay in a shared-memory
  ring and the message describes them; for a model elsewhere (`url`) their bytes
  follow the message over HTTP. Messages are msgpack.
- **Start and Stop.** Nothing is asked of the model outside an episode.
  `start` on `command` begins one and tells the observer, on
  `observer_config`, what the model reads, and so does `resume`; `stop`,
  `intervene` and `quit` end it. A reply that comes after the episode ended is
  discarded.
- **Asking.** One request is with the model at a time, about the newest
  observation, at most `infer_hz` times a second. Older observations that were
  never asked about are dropped.
- **Taking over.** The node keeps the plan the executor reports and decides for
  every chunk whether it starts afresh, because no plan is running, or takes over the running plan,
  when the takeover is expected, which rows are left out, and by when the
  executor must have taken it. A model that asks for it is shown the running
  plan as a prior. The node neither blends nor filters; that is the executor's.
- **Stop-and-go.** With `inference_mode: stop-and-go` every chunk is played
  from its first row on arrival, and the next request waits for the executor to
  report the previous chunk completed and then for a newer observation.
- **Changing the task without a stop.** The new task's first chunk replaces the
  running plan if it can come before the plan ends. Otherwise, and in
  stop-and-go, the arm is stopped where it is and the model is asked from rest.
- **Record.** The node writes no file. Every request is published on `record`
  for the recorder.

[docs/serving.md](docs/serving.md) describes the interfaces, the loop, the
message layout (protocol 5), takeover timing, the record and the edge cases.

## Settings

Each setting is taken from the node's arguments (`--infer-hz 10`), else its
environment variables (`POLICY_INFER_HZ=10`), else the experiment file that
`OPENARM_CONFIG` names (under `nodes:` and the node's id in the dataflow), else
the default. `dora-openarm-local-policy-server --help` lists the arguments. The
settings are validated once at startup: an unknown key, a wrong type or an
out-of-range value stops the node with an error naming the key.

With an experiment file, give all of the node's settings there, and none as
arguments or environment variables in the dataflow: those come first and would
override the file without a word.

```yaml
# The experiment file that OPENARM_CONFIG names
nodes:
  policy-server:
    socket: /dev/shm/policy.socket
    infer_hz: 10
```

| Key | Default | Meaning |
| --- | --- | --- |
| `socket` | one of the two | Unix socket of a model process on this machine |
| `url` | one of the two | `http://` or `https://` address of a model on another machine |
| `token_file` | null | `url` only: file with the access token the model asks for |
| `ca_file` | null | `https` only: PEM file with the certificates to trust in place of the system's, such as the model's self-signed one |
| `start_timeout_sec` | null | how long to wait for the model to become ready; null waits as long as it takes |
| `request_timeout_sec` | 10 | `url` only: a request not answered within this is given up |
| `inference_mode` | `async` | `async` or `stop-and-go` |
| `infer_hz` | 10 | upper bound on request rate |
| `playback_rate` | 1.0 | how fast the model's rows are played: 1 as the model timed them, 0.5 at half speed (interval between rows = model interval / this) |
| `takeover_mode` | `aligned` | `aligned`: every row at its own time; `immediate`: played from arrival |
| `takeover_margin_ms` | 10 | added to the delay estimate for the expected takeover |
| `rtc_takeover_tolerance_ms` | 0 | models with a prior, `aligned` only: a chunk the executor would take over later than this after the expected takeover is rejected; null = only the end of the running plan limits the takeover |
| `rtc_manual_frozen_ms` | null | models with a prior, `async` only: take the chunk to take over this long after the time its rows count from, instead of estimating that from the measured delay |
| `observation_delay_ms` | 0 | how much older than its reference time the observation is taken to be (camera, transport and assembly delays that nothing measures); row 0 is placed this long before the observation time |
| `action_skip_ms` | 0 | rows executed less than this long after the model's observation are left out |
| `action_window_size` | null | rows to execute; null = the rest of the chunk |
| `request_log_every` | 1 | console line for every Nth request; 0 = silent |
| `transport_log_every` | 20 | transport timing line for every Nth observation; 0 = silent |

Exactly one of `socket` and `url` has to be set. `request_timeout_sec` and
`token_file` may only be set with `url`, `ca_file` only with an `https` one, and
`stop-and-go` needs `action_skip_ms: 0`.

`http` is not encrypted, so an `http` url has to lead to this machine (an SSH
tunnel's local port, for one) or to the local network; anything beyond stops the
node at startup and needs `https`.

## Running without a real model

`fake_model.py` is a stand-in that speaks the same protocol, checks every
request strictly and answers with a hold-still trajectory:

```console
python -m dora_openarm_local_policy_server.fake_model --socket-path /dev/shm/fake.socket --prior
```

## Development

```console
PYTHONPATH=src:tests python -m pytest
ruff check src tests
```

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
