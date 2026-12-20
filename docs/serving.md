# Caller-Side Policy Serving

The node owns everything about execution: when the model is reset, when a new
chunk takes over, which rows are handed to the executor, what the model is shown
of the trajectory already being executed, chunk IDs and the record of each
request. The model only predicts: it returns its full chunk of actions.

| File | Role |
| --- | --- |
| `config.py` | settings, read once from the `POLICY_NODE` JSON variable |
| `protocol.py` | handshake, model card, request and reply layout (protocol 5) |
| `timing.py` | delay estimate, the executor's running plan, row times |
| `session.py` | reset, restart, takeover, prior and window decisions; the record |
| `execution.py` | executor receipts and the gate that waits for them |
| `shm_ring.py` | observation arrays in a shared-memory ring |
| `transport.py` | how a request reaches the model: a local socket, or HTTP |
| `main.py` | Dora inputs/outputs and the request loop |
| `fake_model.py` | a stand-in model for running the node without a real one |

## Settings

The launcher passes the experiment file's `policy_node` section unchanged as JSON
in `POLICY_NODE`. Unknown keys, wrong types and out-of-range values stop the node
at startup with the offending key named. There are no per-key environment
variables and no command-line options.

| Key | Default | Meaning |
| --- | --- | --- |
| `socket` | one of the two | Unix socket of a model process on this machine |
| `url` | one of the two | `http://` or `https://` address of a model on another machine |
| `start_timeout_sec` | 600 | how long to wait for the model to become ready |
| `request_timeout_sec` | 10 | `url` only: a request not answered within this is given up |
| `inference_mode` | `async` | `async` or `stop-and-go` |
| `infer_hz` | 10 | upper bound on request rate |
| `playback_rate` | 1.0 | how fast the model's rows are played: 1 as the model timed them, 0.5 at half speed (interval between rows = model interval / this) |
| `takeover_mode` | `aligned` | `aligned`: every row at its own time; `immediate`: played from arrival |
| `takeover_margin_ms` | 10 | added to the delay estimate for the expected takeover |
| `rtc_takeover_tolerance_ms` | 0 | models with a prior, `aligned` only: a chunk the executor would take over later than this after the expected takeover is rejected; null = only the end of the running plan limits the takeover |
| `rtc_manual_frozen_ms` | null | models with a prior, `async` only: take the chunk to take over this long after the time its rows count from, instead of estimating that from the measured delay |
| `observation_delay_ms` | 0 | how much older than its timestamp the observation is taken to be (camera, transport and assembly delays that nothing measures); row 0 is placed this long before the observation time |
| `action_skip_ms` | 0 | rows executed less than this long after the model's observation are left out |
| `action_window_size` | null | rows to execute; null = the rest of the chunk |
| `request_log_every` | 1 | console line for every Nth request; 0 = silent |
| `transport_log_every` | 20 | transport timing line for every Nth observation; 0 = silent |

The node has no prompt of its own: the prompt comes with each observation and
is sent as it is (empty when the observation has none).

## Connection and handshake

The model is named by `socket` or by `url`. The messages are the same either
way; what differs is where the observation's arrays are and what happens when
no reply comes.

### Encoding

Every message is one [msgpack](https://msgpack.org) value: a map of strings,
integers, floats, booleans, nulls, lists and maps, so each field has one type
(the examples below are written as JSON only to be readable). An array is a
map with exactly three keys:

| Key | Type | Meaning |
| --- | --- | --- |
| `dtype` | string | `"<f4"` (float32) or `"|u1"` (uint8) |
| `shape` | list of integers | rows first |
| `data` | binary | the values, row-major, `prod(shape) * itemsize` bytes |

Actions, in a reply and in a `prior`, are always such arrays: float32
`[rows, width]`. The observation's images and state are large and never packed
into the message: each is described by `{dtype, shape, offset}`. With `socket`
they stay in shared memory and `obs.store` names the ring slot the offsets count
from; with `url` there is no `obs.store`, and the offsets count from the bytes
that follow the message in the request body.

### The two ways

**`socket`**: one long-lived Unix socket, messages one after another (msgpack
values delimit themselves), one request in flight. The connection is the
session: a disconnect resets the model, there is no reconnect or replay. Images
and state stay in the shared-memory ring, and the model reads them there.

**`url`**: one HTTP(S) connection, kept open and reopened when it breaks. `GET`
answers the handshake. A `POST` body is the request message followed by the
bytes the observation's arrays lie in, sent as they are in the ring and never
packed; the header `Message-Length` gives the length of the message, so the
receiver reads the rest straight into memory of its own
(`application/octet-stream`). The reply body is the reply message
(`application/msgpack`). The node sends the token in the environment variable
`OPENARM_POLICY_TOKEN`, when set, as `Authorization: Bearer …`; it is not a
setting, so it is in no experiment file. `https` certificates are checked
against the system's. Images are sent as they are, uncompressed. One service
answers one robot.

Over the socket the node sends `{"ping": true}`, over HTTP a `GET`, and waits for

```json
{"ready": true, "protocol": 5, "card": {...}, "zero_copy_input": false,
 "shm_slot_count": 3, "released": []}
```

A model of protocol 4 or earlier speaks lines of JSON and cannot be read at
all. Any other protocol number, a missing card, or `ready` other than true stops the
node with an error status. Over HTTP the node keeps asking while the service is
unreachable or answers 503, until `start_timeout_sec`; any other refusal (a
wrong token, for one) stops it at once. Once ready, the node publishes the `ready` status
with the card as JSON text in the metadata key `model_card`, for whoever
records the run. The node itself writes no file.

### Model card

```json
{"protocol": 5, "name": "…", "version": null, "checkpoint": null,
 "observation": {
   "images": {"cameras": ["camera_ceiling"], "history_dt_ns": [-100000000, 0], "size": [224, 224]},
   "state": {"fields": ["qpos"], "history_dt_ns": [0],
             "parts": [{"name": "right", "size": 8}, {"name": "left", "size": 8}]}},
 "action": {"fields": ["qpos"],
            "parts": [{"name": "right", "size": 8}, {"name": "left", "size": 8}],
            "horizon": 48, "hz": 30.0, "offset": 0.0, "dt_ns": null, "origin_lag": 0.0},
 "params": [],
 "capabilities": {"prior": false}}
```

- `observation.images.cameras`: the cameras the model reads; null = every camera.
  `history_dt_ns` (here and for the state): the times of the rows the model
  wants, relative to the observation, increasing and ending at 0.
- `observation.state.fields`: the state fields the model reads, by the arm's own
  names (`qpos`, `qvel`, …). `parts` says what a state vector is made of; the
  node checks it, and `action.parts`, against what the observation reports.
- `action.fields` must include `qpos`: the executor commands the arms from it.
  Every field has the width of `action.parts`.

The rest of the `action` group says when each row of a prediction is meant to be
executed, counted from the observation the model was given. It takes one of
three forms:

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

## Observation

The observer sends nothing until it has the node's `observer_config`: one Arrow
row `{cameras: list<string> | null, image_history_dt_ns, state_history_dt_ns}`
taken from the card. The node publishes it at every Start, with that Start's `episode_attempt_id`
in the metadata; the observer sends observations only while the config it holds
is the one for its last Start, so each episode's observations are what that
episode's model reads. Each observation is then one row with two tables,
`images` (`timestamp_ns`, one fixed-shape tensor column per camera,
`source_timestamp_ns`) and `states` (`timestamp_ns`, `state` with the arm's
fields, `source_timestamp_ns`), each with its own history. The node copies every
camera sent and the state fields the card lists into one ring slot.

## Request

```json
{"id": "…", "reset": false, "restart": false,
 "obs": {"prompt": "…", "t_ns": 1700000000000000000,
         "images": {"dt_ns": [-100000000, 0],
                    "arrays": {"camera_ceiling": {"dtype": "|u1", "shape": [2, 224, 224, 3], "offset": 0}}},
         "state": {"dt_ns": [0],
                   "arrays": {"qpos": {"dtype": "<f4", "shape": [1, 16], "offset": 301056}}},
         "store": {"path": "…", "ring_size": 0, "slot_count": 3, "slot_size": 0,
                   "slot": 0, "sequence": 1, "payload_size": 0}},
 "prior": {"dt_ns": [0, 33333333], "actions": {"qpos": {"dtype": "<f4", "shape": [2, 16], "data": "…"}}, "frozen": 3},
 "meta": {"episode": 3, "attempt": "…"}}
```

- `reset`: a new episode; the model forgets what it has seen. `restart`: the arm
  is at rest and this chunk will be played from its first row; never sent with a
  prior. A model that keeps something from request to request (the observations
  behind `origin_lag`, a cache of its last chunk) starts again from this one.
- `obs.t_ns` is the observation time. `dt_ns` of `images` and `state` are the
  times of their rows relative to it, oldest first, ending at 0.
- `prior` only when the card sets `capabilities.prior` and a plan is running. It
  is the trajectory the executor is following, read at the times the new
  chunk's rows will have (`dt_ns`, relative to the observation), with every
  action field. Only times the plan covers are sent, so it can be shorter than
  the horizon. `frozen` counts rows of the model's chunk: that many will already
  have been executed when it takes over. It can exceed the rows of the prior.
- `params` are the model parameters the start command set for the episode: the
  JSON object in its `policy_params` metadata, sent unchanged with every request
  until the next Start. They are not in the request record: whoever sends
  Start records them once for the episode. Without it the request has no `params` and the model
  uses its defaults. The model checks them against its card; a name it did not
  declare or an invalid value is an error reply.
- `meta` is for logs — a model must not depend on it.
- `obs.store` names the ring slot the arrays lie in, and every array's `offset`
  counts from the start of that slot. Over HTTP there is no `store`: the slot's
  bytes follow the message in the request body, and the offsets count from there.

## Reply

```json
{"id": "…", "actions": {"qpos": {"dtype": "<f4", "shape": [2, 16], "data": "…"}}, "dt_ns": [0, 33333333],
 "policy_now_ns": 1700000000000000000, "released": [1],
 "debug": {"timing": {"input_read_ms": 0.4, "predict_ms": 31.0, "total_ms": 31.9},
           "log": {}}}
```

- `actions`: every field of the card as a float32 array, the same number of
  rows each and the card's width; null when
  the model has nothing to execute this time.
- `dt_ns` is optional: one integer per row, strictly increasing, in nanoseconds
  after the observation. It is for a model that predicts its row times; when
  present it replaces the card's timing for this reply. Without it the reply
  must have exactly the rows the card declares.
- `policy_now_ns`: the observation time the model took as "now" for these
  actions. A model whose card declares `origin_lag` must give it with every
  reply that has actions; others may leave it out.
- `released` lists the ring sequences the model no longer needs; it is honoured
  even when the actions are discarded or the reply is an error. Over HTTP it is
  empty: the model has its own copy.
- `debug.timing` has exactly these three numbers, measured by the model-side
  runtime for every model alike. Whatever a model measures or wants to note
  itself goes into `debug.log`.

An error reply is `{"error": "text"}` with optional `id` and `released` (HTTP
status 400); the node stops with that text as its status.

Over the socket there is no inference timeout. Over HTTP a request that gets no
reply — `request_timeout_sec` passed, the connection failed, or the service
answered anything but 200 or 400 — is given up: nothing is executed for that
observation, the running plan goes on, and the next observation is asked about
as usual, so the arm stops at the end of its plan if no reply comes until then
and starts again with the first one that does. A reset that was due stays due,
and the delay estimate is not touched. The node logs a warning for the first
lost request, every twentieth in a row, and when replies come again.

## Scheduling

A reader keeps the latest unsent observation while one inference is in flight.
The node waits for `infer_hz` before selecting that observation, not afterwards,
so slow models do not cause catch-up bursts.

An episode is one `episode_attempt_id`. A start command has to carry it, and so
has every observation. A start command may also carry `policy_params`, the
model parameters of the episode as JSON text. Start names the attempt the episode begins with:
observations of another one that are still on their way are dropped. A new
attempt id on a later observation, a task change without a Start, begins a new
episode. An observation id that goes back within an episode is only warned
about; every request's record keeps the id. Stop/Intervene disable output.
Replies for another attempt than the current one are discarded before any row
is selected. Publication and that check share one lock. An in-flight model call
is not cancelled.

`reset: true` is sent on a new episode and repeated until a reply has been
accepted. A prompt change is not signalled. The prompt is in every request, so a
model whose state depends on it compares the prompts itself; execution continues
across the change, prior included.

## Takeover

Row `i` of a chunk belongs at `origin + offset i / playback_rate`, where the
offsets are the reply's `dt_ns` or the card's (`(offset + i) / hz`, or
`dt_ns[i]`). The origin is the observation time moved back by
`observation_delay_ms`. For a model whose card declares `origin_lag` it is the
observation time of the request that many requests back instead (a fraction
lies between two of them, linear in time; the count starts again at a restart).

Rows meant for before the origin are never handed over: their time had passed
before the model was asked.

**The arm at rest.** The node keeps one fact about the executor: whether a plan
is running or the arm is at rest, and since when. It is at rest before the
episode's first plan and from the time a `completed` receipt reports the newest
plan played to its end; an `adopted` receipt means a plan is running.

- At rest, the next chunk is a *restart*: `restart: true` for the model, no
  prior, played from its first row on arrival, marked `reset: true` for the
  executor. It is asked for from the first observation taken (after
  `observation_delay_ms`) later than the arm came to rest; earlier ones are
  passed over. When the reply gives `policy_now_ns`, that time has to be after
  the arm came to rest as well, otherwise the chunk is not executed and the next
  observation restarts again. This is the first chunk of an episode, the chunk
  after a plan that ran out, and every chunk in stop-and-go.
- While a plan is running, stop-and-go asks nothing, and asynchronous inference
  asks for chunks that take over the plan as described below — or asks nothing
  and waits for the plan to end.

A restart is repeated until the executor has adopted a chunk, and the next
request always waits for the executor's receipt of a restart chunk.

**Taking over a running plan.** The same steps apply whether or not the model
takes a prior:

1. *Expected takeover* = `send time + delay estimate + takeover_margin_ms`, rounded
   up to the executor's next command. An executor with a control rate commands
   on a fixed grid (the multiples of its control period) and starts a new plan
   on a grid point; the node reads the period from `control_period_ns` in the
   receipts. The margin therefore only has to cover how much the delay varies.
   It is a prediction of when the executor will start the chunk, not an
   appointment. With `rtc_manual_frozen_ms` it is `origin + that value` instead.
2. *Skip*: the rows executed less than `action_skip_ms` after the origin are not
   handed over (compared to the microsecond, so 100 ms is exactly three rows at
   30 Hz with `action.offset` 0). It is execution time, so with `playback_rate`
   0.5 the same 100 ms covers half as many rows.
3. `frozen` = the number of rows that are skipped or lie before the expected
   takeover, whichever is more. A model that asks for a prior is told this
   number; it is the first row the executor can still act on.
4. With `takeover_mode: aligned` the chunk goes to the executor from the first
   row not skipped, every row with its own time. The executor takes over when
   the chunk arrives, or at the first handed-over row's time when that is still
   ahead, and skips rows already past. With `immediate` the rows after the
   skipped ones are played from arrival.
5. An aligned chunk also carries `takeover_deadline_ns`; the executor rejects a
   chunk it would take over later than that. The deadline is the end of the
   running plan: a chunk taken over after it would start from a pose the arm has
   left behind. For a model with a prior it is in addition no later than
   `max(expected takeover, first handed-over row) + rtc_takeover_tolerance_ms`,
   because the rows after the frozen ones are not tied to the old plan.
   `rtc_takeover_tolerance_ms: null` removes this second limit. An immediate
   chunk has no deadline.

**When nothing is asked.** For an observation taken while a plan runs, the node
sends no request when

- the model takes a prior and there is no delay estimate yet (and no
  `rtc_manual_frozen_ms`): *no delay estimate yet*;
- the expected takeover is not before the end of the running plan: *a new chunk
  could not arrive before its end*;
- with a prior, every row would be frozen or the plan has ended before row 0:
  *every row of a new chunk would be frozen*.

It then waits until the executor reports the plan `completed` and restarts from
rest. A chunk the executor rejects is handled the same way once the plan has
ended. With an inference delay longer than what is left of each plan the node
therefore runs like stop-and-go.

`action_window_size` counts from the row in force at the expected takeover (from
the first handed-over row when no takeover is expected), so the rows that are
past on arrival do not shorten what is left to execute.

The delay sample for a chunk is *executor received − node sent*, taken from the
executor's receipt of it. A reply that hands nothing to the executor (no
actions, or a restart chunk the node does not use) gives no sample. The
estimate is the first sample, then `0.9 × old + 0.1 × new`.

What the executor is sent, by setting:

| `inference_mode` | `takeover_mode` | Model takes a prior | Chunk |
| --- | --- | --- | --- |
| `async` | `aligned` | no | absolute row times, deadline |
| `async` | `aligned` | yes | absolute row times, deadline, `prior_chunk_id` |
| `async` | `immediate` | no | row times from 0 |
| `async` | `immediate` | yes | row times from 0, `prior_chunk_id` |
| `stop-and-go` | any | any | row times from 0, `reset: true` |

A restart chunk is of the last kind whatever the settings.

## Executor contract

`actions` output: an Arrow struct array, one row per handed-over action:
`timestamp_ns` (int64; starting at 0 = play from arrival) and `action`, a struct
with one `list<float32>` per action field of the card. The metadata labels the
chunk as a whole:

| Metadata | Meaning |
| --- | --- |
| `chunk_id` | the request id |
| `start_attempt_id` | the attempt the last Start named. It stays the same when the task changes without a Start, while `episode_attempt_id` follows the observations; the executor plays only chunks of its own last Start |
| `action_parts`, `action_part_sizes` | the card's `action.parts`: the names and sizes the executor splits every field by |
| `takeover_deadline_ns` | reject when taken over later; every aligned chunk that follows an adopted plan |
| `reset` | `true`: the chunk was not computed from the running plan (a restart) |
| `prior_chunk_id` | the plan the prior was sampled from |
| `episode_attempt_id` | the observation's |

Nothing else of the observation metadata is passed on.

`receipt` input: the executor publishes one receipt per chunk event (`chunk_id`,
`status`, `timestamp_ns`, `received_timestamp_ns`, `control_period_ns` when the
executor has a control rate, and for an adoption the `plan`: rows of
`{timestamp_ns, action}`, like the rows the node sends). The plan of an adoption
is one trajectory: what the previous plan commanded before the takeover,
followed by the new plan; the receipt's `timestamp_ns` is where the new one
starts. The node keeps only the newest adopted plan and reads the prior from it;
it stitches nothing together. It takes its delay samples from the `adopted` and
`rejected` receipts, and learns from `completed` that the plan has been played
to its end. A receipt whose `episode_attempt_id` is not the node's current one
is ignored.

When the model takes a prior, and after every restart chunk, the next request
waits for the previous chunk's receipt (`adopted` or `rejected`). No timeout
switches modes.

## Shared-memory ring

Every observation is first copied into a ring slot, whichever way it is then
sent; over HTTP the slot is the buffer the request body is sent from, and it is
free again once the request is over. The transport log line shows both steps:
`prepare_input` is the copy into the ring, `json_request` the encoding of the
message, `write_flush` the sending (over HTTP that includes the arrays' bytes),
`response_wait` the wait for the reply and `json_response` its decoding. The
two `json_` names are from when the messages were JSON; the analysis scripts
read them.

The slot count comes from the handshake. Pending, in-flight and model-retained
slots are protected; a slot is reused only after its sequence was listed in
`released`. Sequence numbers count writes. Payload capacity is fixed by the
first observation.

## Recording

The node writes no file. For every accepted reply, those without actions
included, it publishes one struct on the `record` output after the chunk went to
the executor; the recorder stores it as one row of
`tables/policy_requests.parquet`. A reply discarded as stale (Start, Stop or a
task change arrived meanwhile) leaves no record. The message metadata carries
the observation's `episode_attempt_id`.

One more kind of row has no reply behind it: when the node starts to wait for
the running plan to end, the first observation it sends no request for is
recorded with `decision.no_request_reason` and a null `reply`. Later
observations of the same wait are not recorded. Count requests by the rows that
have a `reply`.

The struct's Arrow type is made from the card (`session.record_type(card)`):
the `action` structs have the card's action fields. A value that does not apply
is null.

| Column | Field | Type | Meaning |
| --- | --- | --- | --- |
| `observation` | `id` | int64 | the observer's count; it rises from Start to Stop |
| | `timestamp_ns` | int64 | when the observer assembled the observation |
| | `prompt` | string | task text sent to the model |
| | `image_source_timestamps` | string | JSON `{camera: [ns per image row]}`: the source time of every frame shown |
| | `state_source_timestamps` | string | JSON `{arm: [ns per state row]}` |
| `prior` | `chunk_id` | string | the plan the prior was read from |
| | `frozen` | int64 | `prior.frozen` as sent |
| | `actions` | list of `{timestamp_ns, action{…}}` | the prior as sent, with absolute times; the whole column is null without a prior |
| `timing` | `observation_received_ns` | int64 | when the observation reached the node |
| | `sent_ns` | int64 | when the node sent the request; null on a wait row |
| | `received_ns` | int64 | when the node had the reply |
| | `delay_estimate_ns` | float64 | the estimate used for this request |
| | `expected_takeover_ns` | int64 | null for a restart, and when no takeover was expected |
| | `policy` | `{input_read_ms, predict_ms, total_ms}` | the reply's `debug.timing` |
| `decision` | `restart` | bool | the request was a restart |
| | `no_request_reason` | string | set on a wait row only |
| | `discard_reason` | string | why nothing was executed for a request: `the reply has no actions`, `policy_now_ns is not after the end of the previous plan`, or `no reply: …` (HTTP only; `reply` and `timing.policy` are then null and `received_ns` is when the node gave up) |
| `reply` | `chunk_id` | string | the request id |
| | `policy_now_ns` | int64 | as the model gave it |
| | `window_start` | int64 | first row handed to the executor; null when discarded |
| | `window_rows` | int64 | number of rows handed to the executor |
| | `actions` | list of `{timestamp_ns, action{…}}` | the model's full reply; each row with the time it is meant for, always absolute |
| `policy_log` | | string | JSON of the model's `debug.log` |

The rows handed to the executor are `reply.actions[window_start : window_start +
window_rows]`; in `immediate` mode the executor is given their times counted
from the first handed-over row instead, and plays from arrival. Executor
receipts are recorded separately, from the executor's own output; join on
`chunk_id`.
