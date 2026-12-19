"""Takeover, prior and windows decided by the node, against the stand-in model."""

import json

import pytest

import pyarrow as pa

from conftest import make_metadata, make_observation, receipt_for
from dora_openarm_local_policy_server import protocol
from dora_openarm_local_policy_server.config import Config
from dora_openarm_local_policy_server.fake_model import FakeModel
from dora_openarm_local_policy_server.session import RECORD_TYPE, Session

MS = 1_000_000
STEP = 33_333_333  # 30 Hz
T0 = 1_700_000_000_000_000_000


class Rig:
    """One session, one stand-in model, a real ring and a hand-driven clock."""

    def __init__(self, ring, model=None, **settings):
        """Build the session from the stand-in model's card."""
        self.ring, self.model = ring, model or FakeModel()
        self.now = T0
        settings = {"socket": "unused", "reset_gap": None, **settings}
        card = protocol.parse_handshake(self.model.handshake()).card
        self.session = Session(Config(**settings), card, clock=lambda: self.now)

    def step(
        self, observation_ns, *, latency_ns=50 * MS, generation=1, send=True,
        prompt="task", **metadata
    ):
        """Send one observation through prepare, the model and complete."""
        written = self.ring.write(make_observation(), make_metadata(observation_ns))
        context = self.session.prepare(
            generation,
            make_metadata(observation_ns, **metadata),
            prompt,
            written.store,
            written.fields,
        )
        reply = json.loads(json.dumps(self.model.infer(context.wire)))
        action = self.session.complete(context, reply, self.now + latency_ns)
        if send:
            self.session.sent(action)
        return context, action

    def start(self):
        """Play the episode's first chunk: asked for at T0, adopted 60 ms later."""
        first, _ = self.step(T0)
        self.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
        return first

    def prepare(self, observation_ns):
        """Only decide what to ask for this observation; None when nothing is asked."""
        return self.session.prepare(1, make_metadata(observation_ns), "task", {}, [])

    def adopt(self, chunk_id, start_ns, value, rows=300, received_ns=None):
        """Report that the executor adopted ``chunk_id`` at ``start_ns`` on a 250 Hz grid."""
        self.session.observe_receipts(
            [
                receipt_for(
                    chunk_id,
                    start_ns,
                    [[value + i * 0.001] * 16 for i in range(rows)],
                    received_ns=received_ns,
                )
            ]
        )


def test_first_chunk_restarts_and_plays_on_arrival(ring):
    """Send no prior on the first chunk and play it from row 0 on arrival."""
    rig = Rig(ring)
    context, action = rig.step(T0 - 20 * MS)
    assert context.wire["reset"] is True and "prior" not in context.wire
    assert set(context.wire) == {"id", "reset", "obs", "meta"}
    assert context.wire["meta"] == {"episode": 3, "attempt": "attempt"}
    assert "t_ns" not in context.wire["obs"] and context.wire["obs"]["history"] == {
        "dt_ns": [0]
    }
    metadata = action["metadata"]
    assert metadata["reset"] is True and metadata["chunk_id"] == context.request_id
    assert metadata["row_timestamps_ns"][:3] == [0, STEP, 2 * STEP]
    assert (
        "takeover_deadline_ns" not in metadata and "based_on_chunk_id" not in metadata
    )
    assert action["record"]["received_timestamp_ns"] == T0 + 50 * MS
    assert len(action["positions"]) == 48


def test_aligned_rows_keep_their_own_times(ring):
    """Place rows on the observation's clock and leave out the skipped ones."""
    rig = Rig(ring, action_skip_ms=2 * STEP / 1e6, action_window_size=10)
    rig.start()
    rig.now = T0 + 100 * MS
    context, action = rig.step(T0 + 80 * MS)
    assert rig.session.mode == "aligned" and context.wire["reset"] is False
    metadata = action["metadata"]
    assert metadata["reset"] is False and action["record"]["window_start"] == 2
    assert (
        metadata["row_timestamps_ns"][0] == T0 + 80 * MS + 2 * STEP
    )  # observation + skipped rows
    # Ten rows from the one in force at the expected takeover, here the first handed over.
    assert context.expected_ns == T0 + 172 * MS and len(action["positions"]) == 10


def test_skip_counts_execution_time_from_the_models_own_origin(ring):
    """100 ms at 30 Hz is three rows wherever the origin is moved; fewer when played slower."""
    for settings, rows in (
        ({"takeover_mode": "immediate"}, 3),
        ({}, 3),
        ({"observation_latency_ms": 30}, 3),
        ({"time_scale": 2.0}, 2),  # rows at 0, 67, 133 ms
        ({"time_scale": 2.0, "takeover_mode": "immediate"}, 2),
    ):
        rig = Rig(ring, FakeModel(origin_lag=1.0), action_skip_ms=100, **settings)
        rig.start()
        rig.now = T0 + 120 * MS
        _, action = rig.step(T0 + 100 * MS)
        assert action["record"]["window_start"] == rows, settings
    # A model whose row 0 lies one interval after the observation loses one row less.
    rig = Rig(ring, FakeModel(offset=1.0), action_skip_ms=100)
    rig.start()
    rig.now = T0 + 120 * MS
    _, action = rig.step(T0 + 100 * MS)
    assert action["record"]["window_start"] == 2


def test_skip_keeps_at_least_that_much_frozen(ring):
    """A skip beyond the expected takeover freezes up to it and hands over from there."""
    settings = {"takeover_margin_ms": 10, "rtc_max_lateness_ms": 40}
    rig = Rig(ring, FakeModel(prior=True), action_skip_ms=200, **settings)
    first, _ = rig.step(T0)
    rig.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
    rig.now = T0 + 200 * MS
    observation_ns = T0 + 180 * MS
    context, action = rig.step(observation_ns)
    # The delay estimate alone expects the takeover 92 ms after the observation
    # (70 ms after the request, on the executor's 4 ms grid): 3 rows.
    assert context.expected_ns == rig.now + 72 * MS
    assert context.frozen == context.wire["prior"]["frozen"] == 6
    first_row = observation_ns + 6 * STEP
    assert action["metadata"]["row_timestamps_ns"][0] == first_row
    assert action["record"]["window_start"] == 6
    # The executor waits for that row, so lateness counts from it.
    assert action["metadata"]["takeover_deadline_ns"] == first_row + 40 * MS
    # A skip short of the expected takeover only leaves its rows out.
    low = Rig(ring, FakeModel(prior=True), action_skip_ms=66, **settings)
    first, _ = low.step(T0)
    low.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
    low.now = T0 + 200 * MS
    context, action = low.step(observation_ns)
    assert context.frozen == 3 and action["record"]["window_start"] == 2
    assert action["metadata"]["takeover_deadline_ns"] == low.now + 72 * MS + 40 * MS


def test_expected_takeover_with_prior(ring):
    """Expect the takeover, freeze the rows before it and tell the executor the deadline."""
    rig = Rig(ring, FakeModel(prior=True), takeover_margin_ms=10, rtc_max_lateness_ms=40)
    first, _ = rig.step(T0)
    assert rig.session.mode == "aligned" and rig.session.gated
    # The executor received the first chunk 60 ms after it was requested and adopted it.
    rig.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
    assert rig.session.delay.value_ns == 60 * MS
    rig.now = T0 + 200 * MS
    observation_ns = T0 + 180 * MS
    context, action = rig.step(observation_ns)
    # 60 ms of delay and 10 ms of margin, rounded up to the executor's 4 ms grid.
    takeover = rig.now + 72 * MS
    frozen = -(-(takeover - observation_ns) // STEP)
    assert context.expected_ns == takeover and context.frozen == frozen == 3
    prior = context.wire["prior"]
    # Only the rows the old trajectory covers: it ends 1076 ms after row 0, so 33 rows, not 48.
    assert (
        prior["frozen"] == 3
        and len(prior["actions"]) == 33
        and len(prior["actions"][0]) == 16
    )
    # Row 0 of the prior is the old trajectory at the observation time.
    assert prior["actions"][0][0] == pytest.approx(1.0 + 0.001 * 30, abs=1e-4)
    metadata = action["metadata"]
    assert metadata["takeover_deadline_ns"] == takeover + 40 * MS
    assert (
        metadata["based_on_chunk_id"] == first.request_id and metadata["reset"] is False
    )
    # The whole chunk is handed over; the executor takes over on arrival and skips the past.
    assert metadata["row_timestamps_ns"][0] == observation_ns
    assert action["record"]["window_start"] == 0 and len(action["positions"]) == 48
    # The stand-in model froze the prefix, so those rows are the old trajectory.
    assert action["positions"][2][0] == pytest.approx(prior["actions"][2][0])


@pytest.mark.parametrize("prior", [True, False])
def test_a_chunk_that_cannot_be_in_time_waits_for_the_plan_to_end(ring, prior):
    """Ask nothing while the plan runs out; start afresh from an observation at rest."""
    rig = Rig(ring, FakeModel(prior=prior, horizon=4))
    first, _ = rig.step(T0)
    rig.adopt(
        first.request_id, T0 + 10 * MS, 1.0, rows=10, received_ns=T0 + 10 * MS
    )  # ends at +46 ms
    # 10 ms of delay and 10 ms of margin: a chunk asked for now takes over at +40 ms.
    rig.now = T0 + 20 * MS
    assert not rig.prepare(T0 + 15 * MS).restart
    # Asked for at +30 ms it would come when the plan has ended: nothing is asked.
    assert rig.session.take_unasked() is None
    rig.now = T0 + 30 * MS
    assert rig.prepare(T0 + 25 * MS) is None
    # The observation that starts the wait is recorded, once, with the numbers behind it.
    unasked = rig.session.take_unasked()
    (row,) = pa.array([unasked["record"]], type=RECORD_TYPE).to_pylist()
    assert row["no_request_reason"] == "a new chunk could not arrive before its end"
    assert row["chunk_id"] is None and row["observation_timestamp_ns"] == T0 + 25 * MS
    assert row["sent_timestamp_ns"] == T0 + 30 * MS and row["delay_estimate_ns"] == 10 * MS
    assert row["expected_takeover_timestamp_ns"] == T0 + 52 * MS  # past the end at +46 ms
    assert unasked["record_metadata"] == {"episode_attempt_id": "attempt"}
    rig.now = T0 + 300 * MS
    assert rig.prepare(T0 + 290 * MS) is None and rig.session.take_unasked() is None
    # The executor reports the plan completed. An observation from before that still
    # shows the arm moving; the first one after it starts a chunk from rest.
    rig.session.observe_receipts(
        [
            {
                "chunk_id": first.request_id,
                "status": "completed",
                "timestamp_ns": T0 + 46 * MS,
                "received_timestamp_ns": T0 + 10 * MS,
            }
        ]
    )
    assert rig.prepare(T0 + 46 * MS) is None
    context, action = rig.step(T0 + 290 * MS)
    # The record says why the node had stopped asking.
    assert context.restart_reason == (
        "plan ended (waited: a new chunk could not arrive before its end)"
    )
    assert "prior" not in context.wire
    assert not context.wire["reset"]  # the model is not told to forget anything
    metadata = action["metadata"]
    assert metadata["reset"] is True and metadata["row_timestamps_ns"][0] == 0
    assert "takeover_deadline_ns" not in metadata
    if not prior:
        return
    # A long plan, but a delay so large that every row would be frozen.
    rig.adopt(
        context.request_id,
        T0 + 300 * MS,
        2.0,
        rows=2000,
        received_ns=T0 + 300 * MS + 400 * MS,
    )
    rig.now = T0 + 800 * MS
    assert rig.session.delay.value_ns == pytest.approx(
        49 * MS
    )  # 0.9 * 10 ms + 0.1 * 400 ms
    # 160 ms from row 0 to the takeover: every row of a 4-row chunk would be frozen.
    assert rig.prepare(T0 + 700 * MS) is None


def test_takeover_deadline_is_never_after_the_end_of_the_plan(ring):
    """A model with a prior adds its own tolerance; the end of the plan limits every chunk."""
    plan_end = T0 + 60 * MS + 299 * 4 * MS

    def deadline(prior, **settings):
        rig = Rig(ring, FakeModel(prior=prior), **settings)
        first, _ = rig.step(T0)
        rig.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
        rig.now = T0 + 200 * MS
        context, action = rig.step(T0 + 180 * MS)
        return context, action["metadata"]["takeover_deadline_ns"]

    context, at = deadline(True)  # no tolerance by default
    assert at == context.expected_ns == T0 + 272 * MS
    assert deadline(True, rtc_max_lateness_ms=40)[1] == T0 + 312 * MS
    assert deadline(True, rtc_max_lateness_ms=5000)[1] == plan_end
    assert deadline(True, rtc_max_lateness_ms=None)[1] == plan_end
    # Without a prior no row is tied to the old plan: any takeover before its end is in time.
    assert deadline(False)[1] == plan_end


def test_settings_that_do_not_fit_the_model_stop_startup(ring):
    """A prior needs aligned rows; the lateness tolerance needs a prior."""
    with pytest.raises(ValueError, match="needs takeover_mode aligned"):
        Rig(ring, FakeModel(prior=True), takeover_mode="immediate")
    with pytest.raises(ValueError, match="rtc_max_lateness_ms only applies"):
        Rig(ring, rtc_max_lateness_ms=40)
    with pytest.raises(ValueError, match="rtc_max_lateness_ms only applies"):
        Rig(ring, FakeModel(prior=True), inference_mode="stop-and-go", rtc_max_lateness_ms=40)


def test_time_scale_stretches_rows_and_prior_grid(ring):
    """Stretch row times and the prior's grid by the time scale."""
    rig = Rig(ring, FakeModel(prior=True), time_scale=2.0, takeover_mode="aligned")
    first, action = rig.step(T0)
    assert action["metadata"]["row_timestamps_ns"][1] == 2 * STEP
    rig.adopt(first.request_id, T0 + 10 * MS, 0.0, rows=1000, received_ns=T0 + 10 * MS)
    rig.now = T0 + 100 * MS
    context, action = rig.step(T0 + 90 * MS)
    rows = context.wire["prior"]["actions"]
    # Old trajectory rises 0.001 per 4 ms; the prior is sampled every 66.7 ms.
    assert rows[1][0] - rows[0][0] == pytest.approx(
        0.001 * (2 * STEP) / (4 * MS), rel=1e-3
    )
    assert (
        action["metadata"]["row_timestamps_ns"][1]
        - action["metadata"]["row_timestamps_ns"][0]
        == 2 * STEP
    )
    assert action["metadata"]["takeover_deadline_ns"] == context.expected_ns


def test_observation_latency_moves_row_zero_back(ring):
    """Move row 0 earlier by the configured observation latency."""
    rig = Rig(ring, observation_latency_ms=30)
    rig.start()
    rig.now = T0 + 100 * MS
    context, action = rig.step(T0 + 80 * MS)
    assert context.origin_ns == T0 + 50 * MS
    assert action["metadata"]["row_timestamps_ns"][0] == T0 + 50 * MS


def test_card_offset_moves_every_row(ring):
    """Row 0 lies ``offset`` intervals after the observation: prior, frozen and handoff follow."""
    rig = Rig(ring, FakeModel(prior=True, offset=1.0), takeover_margin_ms=10)
    first, _ = rig.step(T0)
    rig.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
    rig.now = T0 + 200 * MS
    observation_ns = T0 + 180 * MS
    context, action = rig.step(observation_ns)
    # Rows lie at 213, 247, 280 ms...; the takeover at 272 ms leaves two of them before it.
    assert context.expected_ns == T0 + 272 * MS and context.frozen == 2
    prior = context.wire["prior"]
    # The prior's row 0 is the old trajectory one interval after the observation.
    assert prior["actions"][0][0] == pytest.approx(
        1.0 + 0.001 * (120 * MS + STEP) / (4 * MS), abs=1e-4
    )
    assert action["metadata"]["row_timestamps_ns"][0] == observation_ns + STEP
    assert action["record"]["window_start"] == 0
    assert action["record"]["action_timestamps_ns"][0] == observation_ns + STEP

    early = Rig(ring, FakeModel(offset=-1.5), takeover_mode="aligned")
    early.start()
    early.now = T0 + 100 * MS
    _, action = early.step(T0 + 90 * MS)
    # Rows meant for before the observation are not handed over.
    assert action["record"]["window_start"] == 2
    assert action["metadata"]["row_timestamps_ns"][:2] == [
        T0 + 90 * MS + round(0.5 * STEP),
        T0 + 90 * MS + round(1.5 * STEP),
    ]


def test_card_row_times_need_not_be_even(ring):
    """A card may list every row's offset from the observation instead of a rate."""
    offsets = [10 * MS, 30 * MS, 70 * MS, 150 * MS]
    rig = Rig(ring, FakeModel(prior=True, card_dt_ns=offsets), takeover_margin_ms=10)
    first, _ = rig.step(T0)
    rig.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
    rig.now = T0 + 100 * MS
    observation_ns = T0 + 90 * MS
    context, action = rig.step(observation_ns)
    # Takeover at 172 ms = 82 ms after the observation: rows at 10, 30 and 70 ms are frozen.
    assert context.expected_ns == T0 + 172 * MS and context.frozen == 3
    rows = [row[0] for row in context.wire["prior"]["actions"]]
    assert rows == pytest.approx(
        [1.0 + 0.001 * (30 * MS + offset) / (4 * MS) for offset in offsets], abs=1e-4
    )
    assert action["metadata"]["row_timestamps_ns"] == [
        observation_ns + offset for offset in offsets
    ]


def test_reply_dt_and_missing_timing(ring):
    """Use the reply's own row offsets, and fail when no timing exists at all."""
    rig = Rig(ring, FakeModel(reply_dt=True, horizon=3))
    _, action = rig.step(T0)
    assert action["metadata"]["row_timestamps_ns"] == [0, STEP, round(2e9 / 30)]
    # A reply's own times win over the card and are counted from the observation.
    declared = Rig(ring, FakeModel(horizon=2), takeover_mode="aligned")
    declared.start()
    context = declared.session.prepare(1, make_metadata(T0 + 90 * MS), "task", {}, [])
    reply = {"id": context.request_id, "actions": [[0.0] * 16] * 3}
    with pytest.raises(ValueError, match="the model card declares 2"):
        declared.session.complete(context, reply, T0)
    reply["dt_ns"] = [-5 * MS, 20 * MS, 60 * MS]
    action = declared.session.complete(context, reply, T0)
    # The row 5 ms before the observation is left out.
    assert action["metadata"]["row_timestamps_ns"] == [T0 + 110 * MS, T0 + 150 * MS]
    context = rig.session.prepare(1, make_metadata(T0 + 1), "task", {}, [])
    with pytest.raises(ValueError, match="No action timing"):
        rig.session.complete(
            context, {"id": context.request_id, "actions": [[0.0] * 16]}, T0
        )


def test_stop_and_go_is_always_immediate(ring):
    """Keep stop-and-go immediate and without a prior."""
    rig = Rig(ring, FakeModel(prior=True), inference_mode="stop-and-go")
    first, _ = rig.step(T0)
    rig.adopt(first.request_id, T0 + 10 * MS, 1.0, rows=10, received_ns=T0 + 10 * MS)
    # Nothing is asked while the chunk is played, nor from an observation that shows it.
    rig.now = T0 + 100 * MS
    assert rig.prepare(T0 + 30 * MS) is None
    rig.session.observe_receipts(
        [{"chunk_id": first.request_id, "status": "completed", "timestamp_ns": T0 + 46 * MS}]
    )
    assert rig.prepare(T0 + 46 * MS) is None
    context, action = rig.step(T0 + 90 * MS)
    assert context.restart_reason == "stop-and-go" and "prior" not in context.wire
    assert action["metadata"]["reset"] is True
    assert action["metadata"]["row_timestamps_ns"][0] == 0


def test_a_new_episode_resets_and_restarts_but_a_prompt_change_continues(ring):
    """Reset the model only for what it cannot see; the prompt is in every request."""
    rig = Rig(ring, FakeModel(timestamp=True))
    context, _ = rig.step(T0)
    assert context.reset_reason == "request" and context.wire["obs"]["t_ns"] == T0
    rig.adopt(context.request_id, T0, 1.0)
    context, action = rig.step(T0 + 1, prompt="another task")
    assert context.wire["obs"]["prompt"] == "another task"
    assert context.reset_reason is None and not context.wire["reset"]
    assert not context.restart and not action["metadata"]["reset"]
    context, action = rig.step(T0 + 2, generation=2, prompt="another task")
    assert context.reset_reason == "request" and context.restart and action["metadata"]["reset"]


def test_error_reply_and_wrong_id(ring):
    """Stop on an error reply or a reply to another request."""
    rig = Rig(ring)
    context = rig.session.prepare(1, make_metadata(T0), "task", {}, [])
    with pytest.raises(RuntimeError, match="CUDA"):
        rig.session.complete(context, {"error": "CUDA out of memory"}, T0)
    with pytest.raises(RuntimeError, match="expected"):
        rig.session.complete(context, {"id": "other", "actions": []}, T0)


def test_record_of_every_reply(ring):
    """One record per reply, empty ones included: what was shown, decided and returned."""
    rig = Rig(ring, FakeModel(prior=True), rtc_max_lateness_ms=50)
    sources = json.dumps({"camera_ceiling": [T0 - 5 * MS]})
    first, one = rig.step(T0, source_timestamps=sources)
    rig.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
    rig.now = T0 + 200 * MS
    second, two = rig.step(T0 + 180 * MS)
    empty = rig.session.prepare(1, make_metadata(T0 + 300 * MS), "task", {}, [])
    three = rig.session.complete(
        empty, {"id": empty.request_id, "actions": []}, rig.now + 5 * MS
    )

    # Only what the executor reads goes downstream with the chunk.
    assert set(one["metadata"]) == {
        "episode_attempt_id",
        "reset",
        "chunk_id",
        "row_timestamps_ns",
    }
    assert set(two["metadata"]) - set(one["metadata"]) == {
        "takeover_deadline_ns",
        "based_on_chunk_id",
    }
    for action in (one, two, three):
        assert action["record_metadata"] == {"episode_attempt_id": "attempt"}
    # The record always fits the fixed table type, whatever is missing.
    table = pa.array([one["record"], two["record"], three["record"]], type=RECORD_TYPE)
    assert len(table.type) == 27
    one, two, three = table.to_pylist()

    assert one["chunk_id"] == first.request_id and one["observation_timestamp_ns"] == T0
    assert one["restart_reason"] == "first chunk" and one["reset_reason"] == "request"
    assert one["prior"] is None and one["expected_takeover_timestamp_ns"] is None
    assert one["source_timestamps"] == sources  # the observer's text, as it came
    assert len(one["actions"]) == 48 and one["window_rows"] == 48
    # Played from arrival, yet the record keeps every row's own time.
    assert one["action_timestamps_ns"][:2] == [T0, T0 + STEP]
    assert one["window_start"] == 0 and one["history_dt_ns"] == [0]
    assert json.loads(one["params"]) == {} and "policy_ms" in json.loads(one["timing"])

    assert two["takeover_mode"] == "aligned" and two["frozen"] == 3
    assert two["restart_reason"] is None and two["reset_reason"] is None
    assert two["prior"] == second.prior and two["based_on_chunk_id"] == first.request_id
    assert two["expected_takeover_timestamp_ns"] == second.expected_ns
    assert two["takeover_deadline_ns"] == second.expected_ns + 50 * MS
    assert two["delay_estimate_ns"] == 60 * MS
    assert two["action_timestamps_ns"] == [T0 + 180 * MS + i * STEP for i in range(48)]
    assert two["sent_timestamp_ns"] == T0 + 200 * MS
    assert two["received_timestamp_ns"] == T0 + 250 * MS
    # Rows handed to the executor: where they start and how many.
    assert two["window_start"] == 0 and two["window_rows"] == 48
    assert two["source_timestamps"] is None

    assert three["chunk_id"] == empty.request_id
    assert three["actions"] == [] and three["action_timestamps_ns"] == []
    assert three["window_rows"] == 0


def test_a_rejected_chunk_updates_the_delay_but_not_the_trajectory(ring):
    """Only an adopted plan extends the trajectory the prior is cut from."""
    rig = Rig(ring, FakeModel(prior=True))
    first, _ = rig.step(T0)
    rig.session.observe_receipts(
        [
            {
                "chunk_id": first.request_id,
                "status": "rejected",
                "timestamp_ns": T0 + 70 * MS,
                "received_timestamp_ns": T0 + 70 * MS,
                "rejection_reason": "late beyond tolerance",
            }
        ]
    )
    assert rig.session.timeline.empty
    assert rig.session.delay.value_ns == 70 * MS
