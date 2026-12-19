# Caller-Side Policy Serving

The node owns everything about execution: when the model is reset, when a new
chunk takes over, which rows are handed to the executor, what the model is shown
of the trajectory already being executed, chunk IDs and the record of each
request. The model only predicts: it returns its full chunk of absolute joint positions.

| File | Role |
| --- | --- |
| `config.py` | settings, read once from the `POLICY_NODE` JSON variable |
| `protocol.py` | handshake, model card, request and reply layout (protocol 3) |
| `timing.py` | delay estimate, the stitched executor trajectory, row times |
| `session.py` | reset, takeover, prior and window decisions; the record |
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
| `takeover_mode` | `aligned` | `aligned`: every row at its own time; `immediate`: played from arrival |
| `takeover_margin_ms` | 10 | added to the delay estimate for the expected takeover |
| `rtc_max_lateness_ms` | 0 | models with a prior only: a chunk taking over later than this after the expected takeover is rejected; null = only the end of the running plan limits the takeover |
| `observation_latency_ms` | 0 | how much older than its timestamp the observation is taken to be (camera, transport and assembly delays that nothing measures); row 0 is placed this long before the observation time |
| `action_skip_ms` | 0 | rows executed less than this long after the model's observation are left out |
| `action_window_size` | null | rows to execute; null = the rest of the chunk |
| `reset_gap` | 1.0 | seconds without inference after which the model is reset; null = never |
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
node with an error status. Once ready, the node publishes the `ready` status with
the card as JSON text in the metadata key `model_card`, for whoever records the
run; the node itself writes no file.

From the card the node reads the `action` group, `capabilities.prior`,
`observation.timestamp` and the `params` list.

The `action` group says when each row of a prediction is meant to be executed,
counted from the observation the model was given. It takes one of three forms:

| Form | Card entries | Row `i` lies at |
| --- | --- | --- |
| evenly spaced | `hz`, `horizon`, optional `offset` (default 0) | `(offset + i) / hz` after the observation |
| listed | `dt_ns`: one integer per row, strictly increasing | `dt_ns[i]` nanoseconds after the observation |
| per reply | neither | the reply's own `dt_ns` |

`offset` is counted in row intervals and may be any number: 0 when row 0 is the
pose at the observation, 1 when row 0 is the next step, negative when the model
also predicts rows before the observation. `horizon` is required with `hz`; with
`dt_ns` it is the length of the list. A model that asks for a prior must declare
one of the first two forms, because the prior is sampled at those times before
the model answers. `origin_lag` is described under [Takeover](#takeover).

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
 "meta": {"episode": 3, "attempt": "…"}}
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

`actions` may be empty (no action this time). `dt_ns` is optional: one integer
per row, strictly increasing, in nanoseconds after the observation. It is for a
model that predicts its row times; when present it replaces the card's timing for
this reply. Without it the reply must have exactly the rows the card declares. `released` lists the ring sequences the
model no longer needs; it is honoured even when the actions are discarded or the
reply is an error. An error reply is `{"error": "text"}` with optional `id` and
`released`; the node stops with that text as its status. There is no inference
timeout.

## Scheduling

A reader keeps the latest unsent observation while one inference is in flight.
The node waits for `infer_hz` before selecting that observation, not afterwards,
so slow models do not cause catch-up bursts.

Start and a change of the running task's attempt id advance a local generation.
An observation id that goes back within an episode is only warned about; every
request's record keeps the id. Stop/Intervene disable output. Replies from older generations are
discarded before any row is selected. Publication and the generation check share
one lock. An in-flight model call is not cancelled.

`reset: true` is sent on a new generation or after `reset_gap` idle seconds (not
in stop-and-go): the two things the model cannot see for itself. It is repeated
until a reply has been accepted. A prompt change is not signalled. The prompt is
in every request, so a model whose state depends on it compares the prompts
itself; execution continues across the change, prior included.

## Takeover

Row `i` of a chunk belongs at `origin + time_scale × offset i`, where the offsets
are the reply's `dt_ns` or the card's (`(offset + i) / hz`, or `dt_ns[i]`). The
origin is the observation time, moved back by `origin_lag × (time since the
previous observation)` when the card declares a lag, and by `observation_latency_ms`.

Rows meant for before the origin are never handed over: their time had passed
before the model was asked.

The same steps apply to every chunk that is not a restart, whether or not the
model takes a prior:

1. *Expected takeover* = `send time + delay estimate + takeover_margin_ms`, rounded
   up to the executor's next command. An executor with a control rate commands
   on a fixed grid (the multiples of its control period) and starts a new plan
   on a grid point; the node reads the period from `control_period_ns` in the
   receipts. The margin therefore only has to cover how much the delay varies.
   It is a prediction of when the executor will start the chunk, not an
   appointment.
2. *Skip*: the rows executed less than `action_skip_ms` after the observation
   the model was given are not handed over (compared to the microsecond, so
   100 ms is exactly three rows at 30 Hz with `action.offset` 0). It is counted
   from the origin, so `origin_lag` and `observation_latency_ms` do not change which
   rows these are; it is execution time, so with `time_scale` 2 the same 100 ms
   covers half as many rows.
3. `frozen` = the number of rows that are skipped or lie before the expected
   takeover, whichever is more.
   A model that asks for a prior is told this number; it is the first row the
   executor can still act on.
4. The chunk goes to the executor from the first row not skipped, every row with its
   own time. The executor takes over when the chunk arrives, or at the first
   handed-over row's time when that is still ahead, and skips rows already past.
5. The executor is also given `takeover_deadline_ns` and rejects a chunk it
   would take over later than that. The deadline is the end of the running
   plan: a chunk taken over after it would start from a pose the arm has left
   behind. For a model with a prior it is in addition no later than
   `max(expected takeover, first handed-over row) + rtc_max_lateness_ms`,
   because the rows after the frozen ones are not tied to the old plan.
   `rtc_max_lateness_ms: null` removes this second limit.

**When a chunk cannot be in time.** If the expected takeover is not before the
end of the running plan, or (with a prior) every row would be frozen, the node
sends no request for that observation. It waits until the executor reports the
plan `completed`; the first observation newer than that receipt then gets a
restart chunk, computed with the arm at rest. A chunk the executor rejects is
handled the same way once the plan has ended. With an inference delay longer
than what is left of each plan the node therefore runs like stop-and-go.

Arriving early changes nothing for a model that keeps its frozen rows: up to the
expected takeover the new chunk is the trajectory already being executed.

`action_window_size` counts from the row in force at the expected takeover (from
the first handed-over row when there is no delay estimate yet), so the rows that
are past on arrival do not shorten what is left to execute.

With `takeover_mode: immediate` (always in stop-and-go) the skipped rows are
dropped and the rest is played from the first row on arrival; `frozen` is the
number of skipped rows and there is no deadline. A model with a prior cannot be
run this way asynchronously: the node stops at startup.

The delay sample for a chunk is *executor received − node sent* (node received −
node sent when nothing was handed over). The estimate is the first sample, then
`0.9 × old + 0.1 × new`; after a change of `params` the next sample replaces it.

**The arm at rest.** The node keeps one fact about the executor: whether a plan
is running or the arm is at rest, and since when. It is at rest before the
episode's first plan and from the time a `completed` receipt reports the
newest plan played to its end; an `adopted` receipt means a plan is running.

- At rest, the next chunk is a *restart*: no prior, played from its first row
  on arrival, marked `reset: true` for the executor. It is computed from the
  first observation taken after the arm came to rest; earlier ones are passed
  over. This is the first chunk of an episode, the chunk after a plan that ran
  out, and every chunk in stop-and-go.
- While a plan is running, stop-and-go asks nothing, and asynchronous inference
  asks for chunks that take over the plan as described above.

The only restart sent while a plan is running is for a model with a prior when
there is no delay estimate yet. A restart is repeated until the executor has
adopted a chunk, and the next request always waits for the executor's receipt
of a restart chunk.

What the executor is sent, by setting:

| `inference_mode` | `takeover_mode` | Model takes a prior | Chunk |
| --- | --- | --- | --- |
| `async` | `aligned` | no | absolute row times, deadline |
| `async` | `aligned` | yes | absolute row times, deadline, `prior_chunk_id` |
| `async` | `immediate` | no | row times from 0 |
| `stop-and-go` | any | any | row times from 0, `reset: true` |

A restart chunk is of the last kind whatever the settings.

## Executor contract

`actions` output: an Arrow struct array, one row per handed-over action:
`timestamp_ns` (int64; starting at 0 = play from arrival) and `action`
(`list<float32>`). The metadata labels the chunk as a whole:

| Metadata | Meaning |
| --- | --- |
| `chunk_id` | the request id |
| `takeover_deadline_ns` | reject when taken over later; every aligned chunk that follows an adopted plan |
| `reset` | `true`: the chunk was not computed from the running plan (a restart) |
| `prior_chunk_id` | the plan the prior was sampled from |
| `episode_attempt_id` | the observation's, when it has one |

Nothing else of the observation metadata is passed on.

`receipt` input: the executor publishes one receipt per chunk event (`chunk_id`,
`status`, `timestamp_ns`, `received_timestamp_ns`, `control_period_ns` when the
executor has a control rate, and for an adoption the `plan`: its rows of
`{timestamp_ns, action}`, like the rows the node sends). The node stitches the adopted
plans into one trajectory for the prior, takes its delay samples from the
`adopted` and `rejected` receipts, and learns from `completed` that the plan
has been played to its end. A receipt whose `episode_attempt_id` is not
the node's current one is ignored.

When the model takes a prior, and after every restart chunk, the next request
waits for the previous chunk's receipt (`adopted` or `rejected`). Stop-and-go then asks
again only once the plan is `completed`, from an observation newer than that
receipt's `timestamp_ns`. No timeout switches modes.

## Shared-memory ring

Slot count and input mode come from the handshake. Pending, in-flight and
model-retained slots are protected; a slot is reused only after its sequence was
listed in `released`. Sequence numbers count writes. Payload capacity is fixed by
the first observation.

An optional `state_history` field (`list<list<float32>>`, present only in the
current row) is packed once as its own array; `state_history_delta_indices`,
`state_history_hz` and `state_history_timestamps` must accompany it.

## Recording

The node writes no file. For every accepted reply, empty ones included, it
publishes one struct on the `record` output after the chunk went to the executor;
the recorder stores it as one row of `tables/policy_requests.parquet`. A reply
discarded as stale (Start, Stop or a task change arrived meanwhile) leaves no
record. The message metadata carries the observation's `episode_attempt_id`.

One more kind of row has no reply behind it: when the node starts to wait for
the running plan to end, the first observation it sends no request for is
recorded with `no_request_reason` and no `chunk_id`. Count requests by the rows
that have a `chunk_id`.

The struct has a fixed Arrow type (`session.RECORD_TYPE`); a value that does not
apply is null.

| Column | Type | Meaning |
| --- | --- | --- |
| `chunk_id` | string | the request id |
| `sent_timestamp_ns` | int64 | when the node sent the request |
| `received_timestamp_ns` | int64 | when the node had the reply |
| `prompt` | string | task text sent to the model |
| `observation_timestamp_ns` | int64 | when the observer assembled the observation |
| `observation_id` | int64 | the observer's count of the newest row in the observation; it rises from Start to Stop |
| `history_dt_ns` | list of int64 | `obs.history.dt_ns` as sent |
| `state_history_dt_ns` | list of int64 | `obs.state_history.dt_ns` as sent, if any |
| `source_timestamps` | string | the observer's JSON text: source time of every camera frame and arm sample of each history row |
| `state_history_source_timestamps` | string | the same for the state history |
| `params` | string | JSON of the `params` sent |
| `prior` | list of list of float64 | `prior.actions` as sent; null without a prior |
| `frozen` | int64 | `prior.frozen` |
| `reset_reason` | string | why `reset` was sent (`request`, `idle`); null when it was not |
| `no_request_reason` | string | set only on a row without `chunk_id`: the first observation of a wait, for which no request was sent. `observation_timestamp_ns`, `observation_id`, `sent_timestamp_ns` (when it was decided), `delay_estimate_ns`, `expected_takeover_timestamp_ns` and, when rows were counted, `frozen` hold what the decision was made from; the rest is null. Later observations of the same wait are not recorded |
| `restart_reason` | string | why the chunk was a restart; null when it was not. After a wait it names the cause: `plan ended (waited: a new chunk could not arrive before its end)` or `plan ended (waited: every row of a new chunk would be frozen)`; plain `plan ended` when the plan ran out without the node having held a request back (for example after a rejected chunk) |
| `takeover_mode` | string | mode used for this chunk (`immediate` for a restart) |
| `expected_takeover_timestamp_ns` | int64 | send time + delay estimate + margin, rounded up to the executor's command grid; null for a restart, in `immediate` mode or without an estimate |
| `takeover_deadline_ns` | int64 | what the executor was given; null for a restart, in `immediate` mode or before any plan was adopted |
| `delay_estimate_ns` | float64 | the estimate used for this request |
| `prior_chunk_id` | string | plan the prior was sampled from |
| `actions` | list of list of float64 | the model's full reply |
| `action_timestamps_ns` | list of int64 | when each row of `actions` is meant to be executed; always absolute |
| `window_start` | int64 | first row handed to the executor |
| `window_rows` | int64 | number of rows handed to the executor |
| `model_log` | string | JSON of the model's `debug.log` |
| `timing` | string | JSON of the model's `debug.timing` |

The rows handed to the executor are `actions[window_start : window_start +
window_rows]`, with the matching entries of `action_timestamps_ns`; in
`immediate` mode the executor is given those times counted from the first
handed-over row instead, and plays from arrival. Executor receipts are recorded separately, from the
executor's own output; join on `chunk_id`.
