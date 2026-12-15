# Caller-Side Policy Serving

The node owns everything about execution: when the model is reset, when a new
chunk takes over, which rows are handed to the executor, what the model is shown
of the trajectory already being executed, chunk IDs and the JSONL log. The model
only predicts: it returns its full chunk of absolute joint positions.

| File | Role |
| --- | --- |
| `config.py` | settings, read once from the `POLICY_NODE` JSON variable |
| `protocol.py` | handshake, model card, request and reply layout (protocol 3) |
| `timing.py` | delay estimate, the stitched executor trajectory, row times |
| `session.py` | reset, takeover, prior and window decisions; chunk log |
| `execution.py` | executor feedback and fresh-observation gates |
| `shm_ring.py` | observation arrays in a shared-memory ring |
| `main.py` | Dora inputs/outputs and the socket loop |
| `fake_model.py` | a stand-in model for running the node without a real one |

## Settings

The launcher passes the experiment file's `policy_node` section unchanged as JSON
in `POLICY_NODE`. Unknown keys, wrong types and out-of-range values stop the node
at startup with the offending key named. There are no per-key environment
variables and no command-line options.

| Key | Default | Meaning |
| --- | --- | --- |
| `socket` | required | Unix socket of the model process |
| `start_timeout_sec` | 600 | how long to wait for the model to become ready |
| `inference_mode` | `async` | `async` or `stop-and-go` |
| `infer_hz` | 10 | upper bound on request rate |
| `prompt` | `""` | used when the observation carries no prompt |
| `time_scale` | 1.0 | execution interval = model interval × this |
| `takeover_mode` | by card | `timed`, `aligned` or `immediate` |
| `rtc_margin_ms` | 10 | added to the delay estimate for the takeover time |
| `rtc_max_lateness_ms` | 50 | how late a timed chunk may arrive and still be adopted |
| `rtc_delay_bias_ms` | 0 | moves row 0 earlier than the observation time |
| `action_window_start` | 0 | rows skipped in `aligned`/`immediate` mode |
| `action_window_size` | null | rows handed over; null = the rest of the chunk |
| `reset_gap` | 1.0 | seconds without inference after which the model is reset; null = never |
| `chunk_log_path` | null | JSONL chunk log; `handshake.jsonl` is written beside it |
| `chunk_log_queue_size` | 0 | 0 = unbounded |
| `timing_log_every` | 1 | per-chunk console line; 0 = silent |
| `loop_timing_log_every` | 20 | transport timing line; 0 = silent |

## Connection and handshake

One long-lived Unix socket, one JSON object per line, one request in flight. The
connection is the session: a disconnect resets the model, there is no reconnect
or replay. Images and state travel only through the shared-memory ring.

The node sends `{"ping": true}` and waits for

```json
{"ready": true, "protocol": 3, "card": {...}, "input_mode": "copy", "shm_slot_count": 3}
```

Any other protocol number, a missing card, or `ready` other than true stops the
node with an error status. The reply is appended to `handshake.jsonl`.

From the card the node reads `action.hz`, `action.horizon`, `action.origin_lag`,
`capabilities.prior`, `observation.timestamp` and the `params` list.

## Request

```json
{"id": "…", "reset": false,
 "obs": {"prompt": "…", "t_ns": 0,
         "history": {"dt_ns": [-66666666, -33333333, 0]},
         "state_history": {"dt_ns": [0]},
         "arrays": {"store": {"path": "…", "ring_size": 0, "slot_count": 3, "slot_size": 0,
                              "slot": 0, "sequence": 1, "payload_size": 0},
                    "fields": [{"name": "position", "dtype": "<f4", "shape": [3, 16], "offset": 0}]}},
 "prior": {"actions": [[…]], "frozen": 3},
 "params": {},
 "meta": {"episode": 3, "attempt": "…", "trial": "…"}}
```

- `obs.t_ns` only when the card sets `observation.timestamp`; `state_history`
  only when the observation has one; `prior` only when the card sets
  `capabilities.prior` and a prior exists; `params` only for names the card lists
  that are present in the observation metadata; `meta` is for logs — a model must
  not depend on it.
- History rows run oldest to newest and `dt_ns` ends at 0.
- `prior.actions` is the trajectory the executor is following, resampled from
  row 0's time at the execution interval. Only rows the executor's plan actually
  covers are sent, so it can be shorter than the horizon. `prior.frozen` rows will
  already have been executed when the new chunk takes over.
- Action columns: right arm 7, right gripper 1, left arm 7, left gripper 1.

## Reply

```json
{"id": "…", "actions": [[…]], "dt_ns": [0, 33333333], "released": [1],
 "debug": {"timing": {}, "log": {}}}
```

`actions` may be empty (no action this time). `dt_ns` is optional; without it row
times come from the card's `action.hz`. `released` lists the ring sequences the
model no longer needs; it is honoured even when the actions are discarded or the
reply is an error. An error reply is `{"error": "text"}` with optional `id` and
`released`; the node stops with that text as its status. There is no inference
timeout.

## Scheduling

A reader keeps the latest unsent observation while one inference is in flight.
The node waits for `infer_hz` before selecting that observation, not afterwards,
so slow models do not cause catch-up bursts.

Start, observation-ID rollback and running-task attempt changes advance a local
generation. Stop/Intervene disable output. Replies from older generations are
discarded before any row is selected. Publication and the generation check share
one lock. An in-flight model call is not cancelled.

`reset: true` is sent on a new generation, a trial change, a prompt change, or
after `reset_gap` idle seconds (not in stop-and-go). It is repeated until a reply
has been accepted.

## Takeover

Row `i` of a chunk belongs at `row 0 time + offset i`, where the offsets are the
reply's `dt_ns` or `i / action.hz`, multiplied by `time_scale`. Row 0's time is
the observation time, moved back by `origin_lag × (time since the previous
observation)` when the card declares a lag, and by `rtc_delay_bias_ms`.

| Mode | When the chunk takes over | Rows handed to the executor |
| --- | --- | --- |
| `timed` | at `send time + delay estimate + rtc_margin_ms` | from the last row at or before that time |
| `aligned` | when it arrives | from `action_window_start`, each at its own time |
| `immediate` | when it arrives | from `action_window_start`, played from the first row |

The default is `timed` when the model asks for a prior and `aligned` otherwise;
stop-and-go is always `immediate`. `frozen = ceil((takeover − row 0 time) /
execution interval)`.

The delay sample for a chunk is *executor received − node sent* (node received −
node sent when nothing was handed over). The estimate is the first sample, then
`0.9 × old + 0.1 × new`; after a change of `params` the next sample replaces it.

A chunk is a *restart* — no prior, played from its first row on arrival, executor
told to drop its trajectory — when it is the first of an episode or trial, in
stop-and-go, when `timed` has no delay estimate yet, when the executor's
trajectory ends before the new chunk would arrive, when the frozen rows would
cover the whole horizon, or when row 0 lies outside the known trajectory. The
first-chunk restart is used up only by actions that were actually published.

## Executor contract

`actions` output: Arrow `list<float32>`, one row per handed-over action, with

| Metadata | Meaning |
| --- | --- |
| `chunk_id` | the request id |
| `row_timestamps_ns` | one time per row; starting at 0 = play from arrival |
| `takeover_timestamp_ns`, `max_lateness_ns` | `timed` only |
| `reset` | drop the current trajectory first |
| `based_on_chunk_id` | the plan the prior was sampled from |
| `inference_mode` | `stop-and-go` only |
| `interval`, `generated_timestamp_ns`, `observation_timestamp_ns`, `action_window_start`, `action_window_size`, `action_time_scale`, `execution_interval_ns` | for the record |

`execution_plan` input: the executor publishes its plan and a receipt for every
chunk (`chunk_id`, `positions`, `row_timestamps_ns`, `sample_chunk_id`,
`execution_status`, `received_timestamp_ns`, …). The node stitches the plans
into one trajectory for the prior and takes its delay samples from the receipts.

When the model takes a prior or in stop-and-go, the next request waits for the
previous chunk's receipt. Asynchronous inference continues on `adopted` or
`rejected`; stop-and-go continues only on `completed` (or `rejected`) and then
requires an observation newer than that feedback. No timeout switches modes.

## Shared-memory ring

Slot count and input mode come from the handshake. Pending, in-flight and
model-retained slots are protected; a slot is reused only after its sequence was
listed in `released`. Sequence numbers count writes. Payload capacity is fixed by
the first observation.

An optional `state_history` field (`list<list<float32>>`, present only in the
current row) is packed once as its own array; `state_history_delta_indices`,
`state_history_hz` and `state_history_timestamps` must accompany it.

## Recording

One record per accepted reply goes to the chunk log (schema
`openarm_policy_chunk_v2`): the full chunk, the rows handed over and their times,
takeover mode and time, frozen count, the prior that was sent, reset and restart
reasons, send/receive times, the delay estimate used, the previous chunk's
receipt, per-row source times from the observer, and the model's `debug.log`.
