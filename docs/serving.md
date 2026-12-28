# How the policy node works

This document describes the node in full: its interfaces and message formats,
the loop, how it talks to the model, how a chunk is timed and handed to the
executor, and the edge cases. The settings table is in the
[README](../README.md#settings).

The node owns everything about execution: when the model is reset, when a new
chunk takes over, which rows are handed to the executor, what the model is shown
of the trajectory already being executed, chunk IDs and the record of each
request. The model only predicts: it returns its full chunk of actions.

Code map:

| File | Holds |
| --- | --- |
| `config.py` | settings and their checks, read once at startup |
| `settings.py` | where the settings come from: arguments, environment, the experiment file |
| `protocol.py` | handshake, model card, request and reply layout (protocol 5) |
| `wire.py` | msgpack encoding of messages and arrays |
| `transport.py` | how a request reaches the model: a local socket, or HTTP(S) |
| `shm_ring.py` | observation arrays in a shared-memory ring |
| `session.py` | what is kept from request to request, and the path of every observation and reply through the decisions |
| `takeover.py` | how a chunk takes over the running plan: expected takeover, frozen rows, the prior, the rows handed over, the deadline |
| `timing.py` | delay estimate, the executor's running plan, row times |
| `record.py` | the recorder's row for every request |
| `main.py` | Dora inputs/outputs, the reader, executor receipts and the request loop |
| `fake_model.py` | a stand-in model for running the node without a real one |

## 1. Interfaces

| Direction | Name | Content |
| --- | --- | --- |
| input | `command` | Start or Stop. |
| input | `observation` | One observation from the observer. |
| input | `receipt` | What the executor did with a chunk. |
| output | `actions` | An action chunk for the executor. |
| output | `observer_config` | What the model reads, for the observer. |
| output | `status` | `loading`, `ready` or `error`. |
| output | `record` | One row per request, for the recorder. |

The model is not a Dora node: it is a separate process reached through a Unix
socket or HTTP, see [section 3](#3-connection-and-handshake).

All times are Unix-epoch nanoseconds on this machine's wall clock
(`time.time_ns()`). The observer and the executor have to use the same clock.

### 1.1 `command` input

The value is an Arrow array whose first element is a string.

| Value | Effect |
| --- | --- |
| `start`, `resume` | Begin an episode. Ignored until the model is ready. |
| `stop`, `intervene`, `quit` | End the episode: nothing more is asked or sent. |
| anything else | Ignored; nothing changes. |

A Start, in this document, is a `start` or a `resume`. Its metadata:

| Key | Type | Meaning |
| --- | --- | --- |
| `episode_attempt_id` | string, required | Names the episode that starts. A Start without it stops the node with an error. |
| `policy_params` | string, optional | The model parameters of the episode: a JSON object as text. Anything else stops the node with an error. |

Both groups forget what belonged to the episode before: the observation waiting
to be asked about, the receipts not yet read, and the wait for a receipt. A
Start while an episode runs is therefore a restart. On a Start the node also
publishes `observer_config` (1.5). A request that is with the model at that
moment is not cancelled; its reply is discarded when it comes
([section 2](#2-the-loop)).

### 1.2 `observation` input

Each observation is one row with two tables,
`images` (`timestamp_ns`, one column per camera, `source_timestamp_ns`) and
`states` (`timestamp_ns`, `state` with the arm's fields, `source_timestamp_ns`),
each with its own history. A camera's column is a fixed-shape tensor of pixels,
or binary, one JPEG file per row. The node copies every camera sent and the state
fields the card lists into one ring slot.

Metadata the node reads:

| Key | Meaning |
| --- | --- |
| `episode_attempt_id` | The episode the observation was taken in, see [section 5](#5-episodes-and-scheduling). |
| `reference_timestamp_ns` | The observation time, sent to the model as `obs.t_ns`. |
| `state_parts`, `state_part_sizes` | What a state vector is made of. They have to equal the card's `observation.state.parts` and `action.parts`; otherwise the node stops with an error. |
| `episode_number` | Optional; passed to the model in `meta` for its logs. |

The task prompt is the `task_prompt` field of the value. The node has no prompt
of its own: it sends the observation's as it is (empty when there is none).

### 1.3 `receipt` input

The executor publishes one receipt per chunk event (`chunk_id`,
`status`, `timestamp_ns`, `received_timestamp_ns`, `control_period_ns` when the
executor has a control rate, and for an adoption the `plan`: rows of
`{timestamp_ns, action}`, like the rows the node sends). The plan of an adoption
is one trajectory: what the previous plan commanded before the takeover,
followed by the new plan; the receipt's `timestamp_ns` is where the new one
starts. The node keeps only the newest adopted plan and reads the prior from it;
it stitches nothing together. It takes its delay samples from the `adopted` and
`rejected` receipts, and learns from `completed` that the plan has been played
to its end. A receipt counts when its `episode_attempt_id` names an episode since
the last Start: after a task change the previous task's plan still runs.

When the model takes a prior, and after every restart chunk, the next request
waits for the previous chunk's receipt (`adopted` or `rejected`). No timeout
switches modes; see [section 9](#9-edge-cases) for a receipt that does not come.

### 1.4 `actions` output

**Value.** An Arrow struct array, one row per handed-over action:
`timestamp_ns` (int64; starting at 0 = play from arrival) and `action`, a struct
with one `list<float32>` per action field of the card. 

**Metadata.** It labels the chunk as a whole:

| Metadata | Meaning |
| --- | --- |
| `chunk_id` | the request id; a new one for the chunk that stops the arm at a task change (section 6) |
| `start_attempt_id` | the attempt the last Start named. It stays the same when the task changes without a Start, while `episode_attempt_id` follows the observations; the executor plays only chunks of its own last Start |
| `action_parts`, `action_part_sizes` | the card's `action.parts`: the names and sizes the executor splits every field by |
| `takeover_deadline_ns` | reject when taken over later; every aligned chunk that follows an adopted plan, and a new task's first chunk while a plan runs |
| `reset` | `true`: the chunk was not computed from the running plan (a restart) |
| `prior_chunk_id` | the plan the prior was sampled from |
| `episode_attempt_id` | the observation's |

Nothing else of the observation metadata is passed on.

### 1.5 `observer_config` output

The observer sends nothing until it has the node's `observer_config`: one Arrow
row `{cameras: list<string> | null, image_history_dt_ns, state_history_dt_ns, prepare}`
taken from the card. `prepare` lists, for each camera the card's
`observation.images.prepare` names, `{camera, source, crop, size, interpolation,
encoding, jpeg_quality}` as the card gives them: how that camera's images are
made before they are sent here. The node publishes it at every Start, with that
Start's `episode_attempt_id` in the metadata; the observer sends observations
only while the config it holds is the one for its last Start, so each episode's
observations are what that episode's model reads.

### 1.6 `status` output

The value is a one-element string array; the metadata has `message`.

| Value | When | Metadata |
| --- | --- | --- |
| `loading` | Once, at startup, before the model is asked. | |
| `ready` | Once, when the model has answered the handshake. | `model_card`: the card as the model sent it, as JSON text, for whoever records the run. |
| `error` | Once, before the node exits with an error. | `message`: the error text. |

### 1.7 `record` output

One struct per request, described in [section 8](#8-recording).

## 2. The loop

At startup the node reads its settings, publishes `loading`, starts the reader,
and waits for the model's handshake (as long as it takes, or at most `start_timeout_sec`). Then it
publishes `ready` and the request loop begins. Two threads share a small state
under one lock.

**Reader.** Takes every Dora event.

- `command`: applied at once, as in 1.1.
- `receipt`: kept for the request loop if it belongs to the current episode;
  the receipt a request is waiting for releases that wait.
- `observation`: dropped unless an episode is running and the observation
  belongs to it (section 5). Otherwise it is copied into a slot of the
  shared-memory ring ([section 7](#7-shared-memory-ring)) and becomes the
  *latest observation*. There is one such place: a newer observation replaces an
  older one that has not been asked about. Before it is stored the episode is
  checked again, because a Stop may have come during the copy.
- A Dora `STOP`, or the `observation` input closing, ends the node.

**Request loop.** Repeats these steps:

```text
1. Wait    until there is a latest observation,
           no receipt is owed by the executor (1.3),
           and 1 / infer_hz has passed since the last request of this episode
2. Decide  take the observation and the receipts that came meanwhile;
           work out restart, prior, frozen rows and the expected takeover (section 6)
             nothing to ask -> record the start of the wait once, back to 1
3. Ask     send the request, wait for the reply (section 4)
4. Check   Start, Stop or a new episode came meanwhile?
             yes -> discard the reply: nothing is sent, nothing is recorded
             no  -> choose the rows, publish `actions`, publish `record`
```

One request is with the model at a time. The node waits for `infer_hz` before
it takes the observation, not afterwards, so a slow model causes no catch-up
burst and always gets the newest observation.

Step 4 and the publication share the lock with the reader, so a chunk is never
published for an episode that a Stop has already ended. Two things are done for
a discarded reply as well: the ring slots it lists in `released` are freed, and
an error reply stops the node.

Any error, in either thread, ends the node: it publishes `error` with the text
and exits with it.

## 3. Connection and handshake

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
into the message: each is described by `{dtype, shape, offset}`, and a camera the
card asks for as JPEG by `{"encoding": "jpeg", "files": [[offset, size], ...]}`,
one file per image row. The node passes the files on as they came; the model
decodes them. With `socket` images and state stay in shared memory and
`obs.store` names the ring slot the offsets count from; with `url` there is no
`obs.store`, and the offsets count from the bytes that follow the message in the
request body.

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
(`application/msgpack`). The node sends the token in `token_file`, when set,
as `Authorization: Bearer …`. An `https` certificate is checked against the
system's, or against those in `ca_file` when it is set, and has to name the host
in `url`. `http` is not encrypted: the node resolves the host before it connects
and sends nothing to an address outside this machine and the local network.
Images are sent uncompressed unless the card asks for JPEG (`prepare`). One
service answers one robot.

Over the socket the node sends `{"ping": true}`, over HTTP a `GET`, and waits for

```json
{"ready": true, "protocol": 5, "card": {...}, "zero_copy_input": false,
 "shm_slot_count": 3, "released": []}
```

A model of protocol 4 or earlier speaks lines of JSON and cannot be read at
all. Any other protocol number, a missing card, or `ready` other than true stops the
node with an error status. Over HTTP the node keeps asking while the service is
unreachable or answers 503, until `start_timeout_sec` when one is set; any other refusal (a
wrong token, for one), a certificate it does not trust or an `http` address
outside the local network stops it at once. Once ready, the node publishes the
`ready` status with the card as JSON text in the metadata key `model_card`, for
whoever records the run. The node itself writes no file.

### Model card

```json
{"protocol": 5, "name": "…", "version": null, "checkpoint": null,
 "observation": {
   "images": {"cameras": ["camera_ceiling"], "history_dt_ns": [-100000000, 0],
              "prepare": {"camera_ceiling": {"source": [960, 600], "crop": [8, 0, 951, 600],
                                             "size": [352, 224], "interpolation": "area",
                                             "encoding": "rgb8", "jpeg_quality": null}}},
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
- `observation.images.prepare`: how the observer makes the images of a camera
  named here, in this order; a step whose field is null is left out. Every
  frame must be `source` pixels (width, height); `crop` (x0, y0, x1, y1 in
  source pixels, needs `source`) is cut out and resized to `size` (width,
  height) with OpenCV's `INTER_AREA` (`"area"`) or `INTER_LINEAR` (`"linear"`);
  `encoding` is `"rgb8"`, the pixels, or `"jpeg"`, of `jpeg_quality` 0 to 100
  (null: OpenCV's 95). JPEG is for a model reached over a network: it saves
  bytes, and costs its encoding and the model's decoding. A camera not named
  arrives as captured, in RGB.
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
the model answers. `origin_lag` is described under [Takeover](#6-takeover).

## 4. Request and reply

### 4.1 Request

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

- `reset`: a new episode; the model forgets what it has seen. `restart`: this
  chunk goes on from no plan and will be played from its first row; never sent
  with a prior. A model that keeps something from request to request (the observations
  behind `origin_lag`, a cache of its last chunk) starts again from this one.
- `obs.t_ns` is the observation time. `dt_ns` of `images` and `state` are the
  times of their rows relative to it, oldest first, ending at 0.
- `prior` only when the card sets `capabilities.prior` and a plan is running. It
  is the trajectory the executor is following, read at the times the new
  chunk's rows will have (`dt_ns`, relative to the observation), with every
  action field. Only times the plan covers are sent, so it can be shorter than
  the horizon. `frozen` counts rows of the model's chunk: that many will already
  have been executed when it takes over. It can exceed the rows of the prior.
- `params` are the model parameters the Start set for the episode: the
  JSON object in its `policy_params` metadata, sent unchanged with every request
  until the next Start. They are not in the request record: whoever sends
  Start records them once for the episode. Without it the request has no `params` and the model
  uses its defaults. The model checks them against its card; a name it did not
  declare or an invalid value is an error reply.
- `meta` is for logs — a model must not depend on it.
- `obs.store` names the ring slot the arrays lie in, and every array's `offset`
  counts from the start of that slot. Over HTTP there is no `store`: the slot's
  bytes follow the message in the request body, and the offsets count from there.

### 4.2 Reply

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

## 5. Episodes and scheduling

A reader keeps the latest unsent observation while one inference is in flight.
The node waits for `infer_hz` before selecting that observation, not afterwards,
so slow models do not cause catch-up bursts.

An episode is one `episode_attempt_id`. A Start has to carry it, and so has
every observation. A Start may also carry `policy_params`, the model
parameters of the episode as JSON text. It names the attempt the episode
begins with:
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

Every chunk carries two names for the executor. `episode_attempt_id` is the
episode of its observation. `start_attempt_id` is the episode the last Start
named: it stays the same when the task changes without a Start. The executor
plays only chunks of its own last Start, so a chunk asked for before a Stop and
a new Start is never played after them, while a task change needs no Start.

After a task change the executor goes on with the plan it has. The node keeps
following that plan, and either replaces it with the new task's first chunk or
stops the arm first (section 6). Only a Start forgets it.

## 6. Takeover

Row `i` of a chunk belongs at `origin + offset i / playback_rate`, where the
offsets are the reply's `dt_ns` or the card's (`(offset + i) / hz`, or
`dt_ns[i]`). The origin is the observation time moved back by
`observation_delay_ms`. For a model whose card declares `origin_lag` it is the
observation time of the request that many requests back instead (a fraction
lies between two of them, linear in time; the count starts again at a restart).

Rows meant for before the origin are never handed over: their time had passed
before the model was asked.

**No plan running.** The node keeps one fact about the executor: whether a plan
is running or execution has finished, and since when. Execution has finished
before the first plan after a Start and from the time a `completed` receipt reports
the newest plan played to its end; an `adopted` receipt means a plan is running.
`completed` says the last command is out, not that the arm has settled.

- When execution has finished, the next chunk is a *restart*: `restart: true` for the model, no
  prior, played from its first row on arrival, marked `reset: true` for the
  executor. It is asked for from the first observation taken (after
  `observation_delay_ms`) later than the plan finished; earlier ones are
  passed over. When the reply gives `policy_now_ns`, that time has to be after
  the plan finished as well, otherwise the chunk is not executed and the next
  observation restarts again. This is the first chunk after a Start, the chunk
  after a plan that ran out, and every chunk in stop-and-go.
- While the previous task's plan is running, the new task's first chunk is a
  restart as well. Asynchronous inference asks for it at once if it can come
  before the plan ends; the executor blends it in from the last command.
  Otherwise, and always in stop-and-go, the node stops the arm first: it sends
  one row, the pose the plan has at that moment, with `reset: true` and the
  previous task's `episode_attempt_id`. The executor drops the rest of the plan
  and reports `adopted` and `completed`, and the new task is asked for from rest.
- While any other plan is running, stop-and-go asks nothing, and asynchronous inference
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
   `rtc_takeover_tolerance_ms: null` removes this second limit. A new task's
   first chunk has the end of the running plan as its deadline as well. Any
   other immediate chunk has none.

**When nothing is asked.** For an observation taken while a plan runs, the node
sends no request when

- the plan is the previous task's and the new task's first chunk may not come
  before its end, or the inference is stop-and-go: *the previous task's plan is
  stopped first*;
- the model takes a prior and there is no delay estimate yet (and no
  `rtc_manual_frozen_ms`): *no delay estimate yet*;
- the expected takeover is not before the end of the running plan: *a new chunk
  could not arrive before its end*;
- with a prior, every row would be frozen or the plan has ended before row 0:
  *every row of a new chunk would be frozen*.

It then waits until the executor reports the plan `completed` and restarts. A chunk the executor rejects is handled the same way once the plan has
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

A restart chunk is of the last kind whatever the settings, with a deadline when it
takes the place of the previous task's plan.

## 7. Shared-memory ring

Every observation is first copied into a ring slot, whichever way it is then
sent; over HTTP the slot is the buffer the request body is sent from, and it is
free again once the request is over. The transport log line shows both steps:
`prepare_input` is the copy into the ring, `encode_request` the encoding of the
message, `write_flush` the sending (over HTTP that includes the arrays' bytes),
`response_wait` the wait for the reply and `decode_response` its decoding;
`round_trip` runs from the start of the encoding to the arrival of the reply.

The slot count comes from the handshake. Pending, in-flight and model-retained
slots are protected; a slot is reused only after its sequence was listed in
`released`. Sequence numbers count writes. Payload capacity is fixed by the
first observation, with room for 8 MiB more for each JPEG file in it, since files
change size; only the memory written to is taken.

## 8. Recording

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

The struct's Arrow type is made from the card (`record.record_type(card)`):
the `action` structs have the card's action fields. A value that does not apply
is null.

| Column | Field | Type | Meaning |
| --- | --- | --- | --- |
| `observation` | `id` | int64 | the observer's count; it rises from Start to Stop |
| | `timestamp_ns` | int64 | when the observer assembled the observation |
| | `prompt` | string | task text sent to the model |
| | `image_timestamps_ns` | list of int64 | the time each image row asks for, oldest first; the last equals `timestamp_ns`, and each minus `timestamp_ns` is the `dt_ns` the model was sent. When each camera's frame was taken is in `image_source_timestamps` |
| | `state_timestamps_ns` | list of int64 | the same for the state rows |
| | `image_source_timestamps` | string | JSON `{camera: [ns per image row]}`: the source time of every frame shown |
| | `state_source_timestamps` | string | JSON `{arm: [ns per state row]}` |
| `prior` | `chunk_id` | string | the plan the prior was read from |
| | `frozen` | int64 | `prior.frozen` as sent |
| | `actions` | list of `{timestamp_ns, action{…}}` | the prior as sent, with absolute times; the whole column is null without a prior |
| `timing` | `observation_received_ns` | int64 | when the observation reached the node |
| | `sent_ns` | int64 | when the node sent the request; null on a wait row |
| | `received_ns` | int64 | when the node had the reply |
| | `delay_estimate_ns` | float64 | the estimate used for this request |
| | `expected_takeover_ns` | int64 | null for a chunk asked for at rest, and when no takeover was expected |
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

## 9. Edge cases

- **Start before the model is ready** is ignored, and nothing remembers it.
  Whoever sends Start waits for the `ready` status first.
- **An observation before Start, or after Stop,** is dropped before it is
  copied anywhere. Nothing is asked of the model outside an episode.
- **Observations of the previous episode right after Start.** Until the first
  observation of the Start's own episode has come, an observation that names
  another episode is taken as left over and dropped. After that, another episode
  on an observation is a task change and begins a new episode without a Start.
- **A reply that comes after Stop, Start or a task change** moves nothing: no
  chunk, no record, no delay sample. The model call itself is never cancelled,
  so the next episode's first request waits for it to return.
- **A receipt that does not come.** While the next request waits for the
  executor's receipt of a chunk, nothing is asked, so the arm stays at the end
  of its plan. After 2 seconds the node logs one warning that names the chunk.
  The wait ends with the receipt, a Stop or a Start; it is never given up. An
  executor that drops a chunk silently (a chunk of another Start, or one that
  arrives while it is disabled) sends no receipt.
- **A model that keeps its inputs** after it has answered names the number of
  ring slots it needs in the handshake (`shm_slot_count`, at least three). A slot
  it has not listed in `released` is not written again. If every slot is held, the node stops with `No free
  shared-memory policy ring slot`.
- **An observation larger than the first one** (more cameras, larger images, a
  longer history) does not fit the ring and stops the node.
- **A model error reply** stops the node, also when the reply would have been
  discarded.
- **No reply over HTTP** does not stop the node, see [4.2](#42-reply).
- **Settings are fixed for the life of the process.** Restart the node to change
  one.
