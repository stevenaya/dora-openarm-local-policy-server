"""Restart, takeover, prior and windows decided by the node, against the stand-in model."""

import json

import pytest

import pyarrow as pa

from conftest import MS, make_metadata, make_observation, model_reply, receipt_for
from dora_openarm_local_policy_server import protocol, wire
from dora_openarm_local_policy_server.config import Config
from dora_openarm_local_policy_server.fake_model import FakeModel
from dora_openarm_local_policy_server.session import Session

STEP = 33_333_333  # 30 Hz
T0 = 1_700_000_000_000_000_000


class Rig:
    """One session, one stand-in model, a real ring and a hand-driven clock."""

    def __init__(self, ring, model=None, **settings):
        """Build the session from the stand-in model's card."""
        self.ring, self.model = ring, model or FakeModel()
        self.now = T0
        self.card = protocol.parse_handshake(self.model.handshake()).card
        self.session = Session(
            Config(socket="unused", **settings), self.card, clock=lambda: self.now
        )

    def prepare(self, observation_ns, *, prompt="task", params=None, **metadata):
        """Decide what to ask for this observation; None when nothing is asked."""
        written = self.ring.write(
            make_observation(observation_ns, prompt=prompt), self.card.state_fields
        )
        return self.session.prepare(
            make_metadata(observation_ns, **metadata),
            written,
            observation_ns + MS,
            params,
        )

    def step(self, observation_ns, *, latency_ns=50 * MS, send=True, **how):
        """Send one observation through prepare, the model and complete."""
        context = self.prepare(observation_ns, **how)
        # Both ways through the encoding, as on the socket.
        request = wire.unpack(wire.pack(context.wire))
        reply = wire.unpack(wire.pack(self.model.infer(request)))
        action = self.session.complete(context, reply, self.now + latency_ns)
        if send:
            self.session.sent(action)
        return context, action

    def start(self):
        """Play the episode's first chunk: asked for at T0, adopted 60 ms later."""
        first, _ = self.step(T0)
        self.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
        return first

    def adopt(self, chunk_id, start_ns, value, rows=300, received_ns=None, more=()):
        """Report that the executor adopted ``chunk_id`` at ``start_ns`` on a 250 Hz grid."""
        self.session.observe_receipts(
            [
                receipt_for(
                    chunk_id,
                    start_ns,
                    [[value + i * 0.001] * 16 for i in range(rows)],
                    received_ns=received_ns,
                    more=more,
                )
            ]
        )

    def complete(self, chunk_id, at_ns):
        """Report that the executor played ``chunk_id`` to its end at ``at_ns``."""
        self.session.observe_receipts(
            [
                {
                    "chunk_id": chunk_id,
                    "status": "completed",
                    "timestamp_ns": at_ns,
                    "control_period_ns": 4 * MS,
                }
            ]
        )


def test_first_chunk_restarts_and_plays_on_arrival(ring):
    """Send no prior on the first chunk and play it from row 0 on arrival."""
    rig = Rig(ring)
    context, action = rig.step(T0 - 20 * MS)
    sent = context.wire
    assert sent["reset"] is True and sent["restart"] is True
    assert set(sent) == {"id", "reset", "restart", "obs", "meta"}
    assert sent["meta"] == {"episode": 3, "attempt": "attempt"}
    assert sent["obs"]["t_ns"] == T0 - 20 * MS and sent["obs"]["prompt"] == "task"
    assert sent["obs"]["images"] == {"dt_ns": [0], "arrays": {}}
    assert sent["obs"]["state"]["dt_ns"] == [0]
    metadata = action["metadata"]
    assert metadata["reset"] is True and metadata["chunk_id"] == context.request_id
    assert action["timestamps_ns"][:3] == [0, STEP, 2 * STEP]
    assert "takeover_deadline_ns" not in metadata and "prior_chunk_id" not in metadata
    assert action["record"]["timing"]["received_ns"] == T0 + 50 * MS
    assert list(action["actions"]) == ["qpos"] and len(action["actions"]["qpos"]) == 48


def test_aligned_rows_keep_their_own_times(ring):
    """Place rows on the observation's clock and leave out the skipped ones."""
    rig = Rig(ring, action_skip_ms=2 * STEP / 1e6, action_window_size=10)
    rig.start()
    rig.now = T0 + 100 * MS
    context, action = rig.step(T0 + 80 * MS)
    assert rig.session.mode == "aligned"
    assert context.wire["reset"] is False and context.wire["restart"] is False
    assert action["metadata"]["reset"] is False
    assert action["record"]["reply"]["window_start"] == 2
    assert (
        action["timestamps_ns"][0] == T0 + 80 * MS + 2 * STEP
    )  # observation + skipped rows
    # Ten rows from the one in force at the expected takeover, here the first handed over.
    assert (
        context.takeover.expected_ns == T0 + 172 * MS
        and len(action["actions"]["qpos"]) == 10
    )


def test_skip_counts_execution_time_from_the_models_own_origin(ring):
    """100 ms at 30 Hz is three rows wherever the origin is moved; fewer when played slower."""
    for settings, rows in (
        ({"takeover_mode": "immediate"}, 3),
        ({}, 3),
        ({"observation_delay_ms": 30}, 3),
        ({"playback_rate": 0.5}, 2),  # rows at 0, 67, 133 ms
        ({"playback_rate": 0.5, "takeover_mode": "immediate"}, 2),
    ):
        rig = Rig(ring, FakeModel(origin_lag=1.0), action_skip_ms=100, **settings)
        rig.start()
        rig.now = T0 + 120 * MS
        _, action = rig.step(T0 + 100 * MS)
        assert action["record"]["reply"]["window_start"] == rows, settings
    # A model whose row 0 lies one interval after the observation loses one row less.
    rig = Rig(ring, FakeModel(offset=1.0), action_skip_ms=100)
    rig.start()
    rig.now = T0 + 120 * MS
    _, action = rig.step(T0 + 100 * MS)
    assert action["record"]["reply"]["window_start"] == 2


def test_skip_keeps_at_least_that_much_frozen(ring):
    """A skip beyond the expected takeover freezes up to it and hands over from there."""
    settings = {"takeover_margin_ms": 10, "rtc_takeover_tolerance_ms": 40}
    rig = Rig(ring, FakeModel(prior=True), action_skip_ms=200, **settings)
    rig.start()
    rig.now = T0 + 200 * MS
    observation_ns = T0 + 180 * MS
    context, action = rig.step(observation_ns)
    # The delay estimate alone expects the takeover 92 ms after the observation
    # (70 ms after the request, on the executor's 4 ms grid): 3 rows.
    assert context.takeover.expected_ns == rig.now + 72 * MS
    assert context.takeover.frozen == context.wire["prior"]["frozen"] == 6
    first_row = observation_ns + 6 * STEP
    assert action["timestamps_ns"][0] == first_row
    assert action["record"]["reply"]["window_start"] == 6
    # The executor waits for that row, so lateness counts from it.
    assert action["metadata"]["takeover_deadline_ns"] == first_row + 40 * MS
    # A skip short of the expected takeover only leaves its rows out.
    low = Rig(ring, FakeModel(prior=True), action_skip_ms=66, **settings)
    low.start()
    low.now = T0 + 200 * MS
    context, action = low.step(observation_ns)
    assert (
        context.takeover.frozen == 3 and action["record"]["reply"]["window_start"] == 2
    )
    assert action["metadata"]["takeover_deadline_ns"] == low.now + 72 * MS + 40 * MS


def test_expected_takeover_with_prior(ring):
    """Expect the takeover, freeze the rows before it and tell the executor the deadline."""
    rig = Rig(
        ring, FakeModel(prior=True), takeover_margin_ms=10, rtc_takeover_tolerance_ms=40
    )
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
    assert (
        context.takeover.expected_ns == takeover
        and context.takeover.frozen == frozen == 3
    )
    prior = context.wire["prior"]
    # Only the rows the old trajectory covers: it ends 1076 ms after row 0, so 33 rows, not 48.
    assert set(prior) == {"dt_ns", "actions", "frozen"} and prior["frozen"] == 3
    assert prior["dt_ns"] == [index * STEP for index in range(33)]
    assert (
        len(prior["actions"]["qpos"]) == 33 and len(prior["actions"]["qpos"][0]) == 16
    )
    # Row 0 of the prior is the old trajectory at the observation time.
    assert prior["actions"]["qpos"][0][0] == pytest.approx(1.0 + 0.001 * 30, abs=1e-4)
    metadata = action["metadata"]
    assert metadata["takeover_deadline_ns"] == takeover + 40 * MS
    assert metadata["prior_chunk_id"] == first.request_id and metadata["reset"] is False
    # The whole chunk is handed over; the executor takes over on arrival and skips the past.
    assert action["timestamps_ns"][0] == observation_ns
    assert action["record"]["reply"]["window_start"] == 0
    assert len(action["actions"]["qpos"]) == 48
    # The stand-in model froze the prefix, so those rows are the old trajectory.
    assert action["actions"]["qpos"][2][0] == pytest.approx(
        prior["actions"]["qpos"][2][0]
    )


def test_every_action_field_goes_to_the_model_and_to_the_executor(ring):
    """The prior and the chunk hold each field the card declares, row for row."""
    rig = Rig(ring, FakeModel(prior=True, fields=("qpos", "torque")))
    first, action = rig.step(T0)
    assert list(action["actions"]) == ["qpos", "torque"]
    rig.adopt(
        first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS, more=("torque",)
    )
    rig.now = T0 + 200 * MS
    context, action = rig.step(T0 + 180 * MS)
    prior = context.wire["prior"]["actions"]
    assert set(prior) == {"qpos", "torque"} and len(prior["torque"]) == len(
        prior["qpos"]
    )
    assert prior["torque"][0][0] == pytest.approx(-prior["qpos"][0][0])
    assert len(action["actions"]["torque"]) == len(action["actions"]["qpos"]) == 48
    recorded = action["record"]["prior"]["actions"][0]
    assert recorded["timestamp_ns"] == T0 + 180 * MS
    assert recorded["action"]["torque"] == prior["torque"][0].tolist()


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
    (row,) = pa.array([unasked["record"]], type=rig.session.record_type).to_pylist()
    assert row["decision"] == {
        "restart": None,
        "no_request_reason": "a new chunk could not arrive before its end",
        "discard_reason": None,
    }
    assert row["reply"] is None and row["prior"] is None and row["policy_log"] is None
    assert row["observation"]["timestamp_ns"] == T0 + 25 * MS
    assert row["timing"] == {
        "observation_received_ns": T0 + 26 * MS,
        "sent_ns": None,  # nothing was sent
        "received_ns": None,
        "delay_estimate_ns": 10 * MS,
        "expected_takeover_ns": T0 + 52 * MS,  # past the end at +46 ms
        "policy": None,
    }
    assert unasked["record_metadata"] == {"episode_attempt_id": "attempt"}
    rig.now = T0 + 300 * MS
    assert rig.prepare(T0 + 290 * MS) is None and rig.session.take_unasked() is None
    # The executor reports the plan completed. An observation from before that still
    # shows the arm moving; the first one after it starts a chunk from rest.
    rig.complete(first.request_id, T0 + 46 * MS)
    assert rig.prepare(T0 + 46 * MS) is None
    context, action = rig.step(T0 + 290 * MS)
    assert context.restart and "prior" not in context.wire
    assert context.wire["restart"] is True
    assert not context.wire["reset"]  # the model is not told to forget anything
    metadata = action["metadata"]
    assert metadata["reset"] is True and action["timestamps_ns"][0] == 0
    assert "takeover_deadline_ns" not in metadata
    assert action["record"]["decision"]["restart"] is True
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
    reason = rig.session.take_unasked()["record"]["decision"]["no_request_reason"]
    assert reason == "every row of a new chunk would be frozen"


def test_takeover_deadline_is_never_after_the_end_of_the_plan(ring):
    """A model with a prior adds its own tolerance; the end of the plan limits every chunk."""
    plan_end = T0 + 60 * MS + 299 * 4 * MS

    def deadline(prior, **settings):
        rig = Rig(ring, FakeModel(prior=prior), **settings)
        rig.start()
        rig.now = T0 + 200 * MS
        context, action = rig.step(T0 + 180 * MS)
        return context, action["metadata"]["takeover_deadline_ns"]

    context, at = deadline(True)  # no tolerance by default
    assert at == context.takeover.expected_ns == T0 + 272 * MS
    assert deadline(True, rtc_takeover_tolerance_ms=40)[1] == T0 + 312 * MS
    assert deadline(True, rtc_takeover_tolerance_ms=5000)[1] == plan_end
    assert deadline(True, rtc_takeover_tolerance_ms=None)[1] == plan_end
    # Without a prior no row is tied to the old plan: any takeover before its end is in time.
    assert deadline(False)[1] == plan_end


def test_settings_that_do_not_fit_the_model_stop_startup(ring):
    """The takeover tolerance needs a prior and aligned rows; the manual frozen time a prior."""
    for model, settings in (
        (FakeModel(), {}),
        (FakeModel(prior=True), {"inference_mode": "stop-and-go"}),
        (FakeModel(prior=True), {"takeover_mode": "immediate"}),
    ):
        with pytest.raises(ValueError, match="rtc_takeover_tolerance_ms only applies"):
            Rig(ring, model, rtc_takeover_tolerance_ms=40, **settings)
    for model, settings in (
        (FakeModel(), {}),
        (FakeModel(prior=True), {"inference_mode": "stop-and-go"}),
    ):
        with pytest.raises(ValueError, match="rtc_manual_frozen_ms only applies"):
            Rig(ring, model, rtc_manual_frozen_ms=100, **settings)


def test_a_prior_with_immediate_takeover_has_no_deadline(ring):
    """The model is shown the running plan; its chunk is played from arrival whenever it comes."""
    rig = Rig(ring, FakeModel(prior=True), takeover_mode="immediate")
    rig.start()
    rig.now = T0 + 200 * MS
    context, action = rig.step(T0 + 180 * MS)
    assert context.wire["prior"]["frozen"] == 3
    assert action["timestamps_ns"][0] == 0 and len(action["actions"]["qpos"]) == 48
    assert "takeover_deadline_ns" not in action["metadata"]
    assert action["metadata"]["prior_chunk_id"] == context.prior["chunk_id"]


def test_manual_frozen_time_replaces_the_delay_estimate(ring):
    """Told how long after its origin a chunk takes over, the node needs no measured delay."""
    rig = Rig(ring, FakeModel(prior=True), rtc_manual_frozen_ms=90)
    first, _ = rig.step(T0, send=False)  # no delay is ever measured
    rig.adopt(first.request_id, T0 + 60 * MS, 1.0)
    assert rig.session.delay.value_ns is None
    rig.now = T0 + 200 * MS
    context, _ = rig.step(T0 + 180 * MS)
    assert (
        context.takeover.expected_ns == T0 + 270 * MS
        and context.wire["prior"]["frozen"] == 3
    )
    # Without it nothing says how much of the plan will have been executed.
    rig = Rig(ring, FakeModel(prior=True))
    first, _ = rig.step(T0, send=False)
    rig.adopt(first.request_id, T0 + 60 * MS, 1.0)
    rig.now = T0 + 200 * MS
    assert rig.prepare(T0 + 180 * MS) is None
    reason = rig.session.take_unasked()["record"]["decision"]["no_request_reason"]
    assert reason == "no delay estimate yet"


def test_playback_rate_stretches_rows_and_prior_grid(ring):
    """Played at half speed, rows and the prior's grid lie twice as far apart."""
    rig = Rig(ring, FakeModel(prior=True), playback_rate=0.5)
    first, action = rig.step(T0)
    assert action["timestamps_ns"][1] == 2 * STEP
    rig.adopt(first.request_id, T0 + 10 * MS, 0.0, rows=1000, received_ns=T0 + 10 * MS)
    rig.now = T0 + 100 * MS
    context, action = rig.step(T0 + 90 * MS)
    rows = context.wire["prior"]["actions"]["qpos"]
    # Old trajectory rises 0.001 per 4 ms; the prior is sampled every 66.7 ms.
    assert rows[1][0] - rows[0][0] == pytest.approx(
        0.001 * (2 * STEP) / (4 * MS), rel=1e-3
    )
    assert context.wire["prior"]["dt_ns"][1] == 2 * STEP
    assert action["timestamps_ns"][1] - action["timestamps_ns"][0] == 2 * STEP
    assert action["metadata"]["takeover_deadline_ns"] == context.takeover.expected_ns


def test_observation_delay_moves_row_zero_back_and_the_restart_later(ring):
    """An observation is taken to show the world as it was the configured delay earlier."""
    rig = Rig(ring, observation_delay_ms=30)
    first = rig.start()
    rig.now = T0 + 100 * MS
    context, action = rig.step(T0 + 80 * MS)
    assert context.takeover.origin_ns == T0 + 50 * MS
    assert action["timestamps_ns"][0] == T0 + 50 * MS
    # At rest since +500 ms: an observation stamped 20 ms later still shows the motion.
    rig.complete(first.request_id, T0 + 500 * MS)
    rig.now = T0 + 600 * MS
    assert rig.prepare(T0 + 520 * MS) is None
    assert rig.prepare(T0 + 540 * MS).restart


def test_card_offset_moves_every_row(ring):
    """Row 0 lies ``offset`` intervals after the observation: prior, frozen and handoff follow."""
    rig = Rig(ring, FakeModel(prior=True, offset=1.0), takeover_margin_ms=10)
    rig.start()
    rig.now = T0 + 200 * MS
    observation_ns = T0 + 180 * MS
    context, action = rig.step(observation_ns)
    # Rows lie at 213, 247, 280 ms...; the takeover at 272 ms leaves two of them before it.
    assert (
        context.takeover.expected_ns == T0 + 272 * MS and context.takeover.frozen == 2
    )
    prior = context.wire["prior"]
    # The prior's row 0 is the old trajectory one interval after the observation.
    assert prior["dt_ns"][0] == STEP
    assert prior["actions"]["qpos"][0][0] == pytest.approx(
        1.0 + 0.001 * (120 * MS + STEP) / (4 * MS), abs=1e-4
    )
    assert action["timestamps_ns"][0] == observation_ns + STEP
    reply = action["record"]["reply"]
    assert reply["window_start"] == 0
    assert reply["actions"][0]["timestamp_ns"] == observation_ns + STEP

    early = Rig(ring, FakeModel(offset=-1.5), takeover_mode="aligned")
    early.start()
    early.now = T0 + 100 * MS
    _, action = early.step(T0 + 90 * MS)
    # Rows meant for before the observation are not handed over.
    assert action["record"]["reply"]["window_start"] == 2
    assert action["timestamps_ns"][:2] == [
        T0 + 90 * MS + round(0.5 * STEP),
        T0 + 90 * MS + round(1.5 * STEP),
    ]


def test_card_row_times_need_not_be_even(ring):
    """A card may list every row's offset from the observation instead of a rate."""
    offsets = [10 * MS, 30 * MS, 70 * MS, 150 * MS]
    rig = Rig(ring, FakeModel(prior=True, card_dt_ns=offsets), takeover_margin_ms=10)
    rig.start()
    rig.now = T0 + 100 * MS
    observation_ns = T0 + 90 * MS
    context, action = rig.step(observation_ns)
    # Takeover at 172 ms = 82 ms after the observation: rows at 10, 30 and 70 ms are frozen.
    assert (
        context.takeover.expected_ns == T0 + 172 * MS and context.takeover.frozen == 3
    )
    assert context.wire["prior"]["dt_ns"] == offsets
    rows = [row[0] for row in context.wire["prior"]["actions"]["qpos"]]
    assert rows == pytest.approx(
        [1.0 + 0.001 * (30 * MS + offset) / (4 * MS) for offset in offsets], abs=1e-4
    )
    assert action["timestamps_ns"] == [observation_ns + offset for offset in offsets]


def test_reply_dt_and_missing_timing(ring):
    """Use the reply's own row offsets, and fail when no timing exists at all."""
    rig = Rig(ring, FakeModel(reply_dt=True, horizon=3))
    _, action = rig.step(T0)
    assert action["timestamps_ns"] == [0, STEP, round(2e9 / 30)]
    # A reply's own times win over the card and are counted from the observation.
    declared = Rig(ring, FakeModel(horizon=2))
    declared.start()
    context = declared.prepare(T0 + 90 * MS)
    reply = model_reply(context.request_id, 3)
    with pytest.raises(ValueError, match="the model card declares 2"):
        declared.session.complete(context, reply, T0)
    reply["dt_ns"] = [-5 * MS, 20 * MS, 60 * MS]
    action = declared.session.complete(context, reply, T0)
    # The row 5 ms before the observation is left out.
    assert action["timestamps_ns"] == [T0 + 110 * MS, T0 + 150 * MS]
    context = rig.prepare(T0 + 1)
    with pytest.raises(ValueError, match="No action timing"):
        rig.session.complete(context, model_reply(context.request_id, 1), T0)


def test_a_lagging_model_counts_rows_from_an_earlier_observation(ring):
    """With origin_lag the rows count from the observation that many requests back."""
    for lag, origin in ((1.0, T0), (0.5, T0 + 50 * MS), (3.0, T0)):
        rig = Rig(ring, FakeModel(origin_lag=lag))
        rig.start()
        rig.now = T0 + 120 * MS
        context, action = rig.step(T0 + 100 * MS)
        assert context.takeover.origin_ns == origin, lag
        assert action["timestamps_ns"][0] == origin
    # One request later a lag of three still reaches the first of the three seen.
    rig.now = T0 + 220 * MS
    context, action = rig.step(T0 + 200 * MS)
    assert context.takeover.origin_ns == T0
    assert action["record"]["reply"]["policy_now_ns"] == T0


def test_a_restart_chunk_from_before_the_arm_came_to_rest_is_not_executed(ring):
    """A lagging model says which observation its actions start from; the node checks it."""
    rig = Rig(ring, FakeModel(origin_lag=1.0, horizon=4))
    first = rig.start()
    rig.complete(first.request_id, T0 + 500 * MS)
    rig.now = T0 + 620 * MS
    context = rig.prepare(T0 + 600 * MS)
    assert context.restart
    with pytest.raises(ValueError, match="policy_now_ns"):
        rig.session.complete(context, model_reply(context.request_id, 4), rig.now)
    # The model still counted from an observation in which the arm was moving.
    stale = model_reply(context.request_id, 4, policy_now_ns=T0 + 500 * MS)
    action = rig.session.complete(context, stale, rig.now + 30 * MS)
    assert action["actions"] is None and action["timestamps_ns"] == []
    assert action["metadata"]["reset"] is False and "chunk_id" not in action["metadata"]
    decision = action["record"]["decision"]
    assert decision["discard_reason"] == (
        "policy_now_ns is not after the end of the previous plan"
    )
    reply = action["record"]["reply"]
    assert len(reply["actions"]) == 4 and "window_start" not in reply
    # The arm is still at rest: the next observation restarts again, and a reply
    # that starts from it is executed.
    context = rig.prepare(T0 + 700 * MS)
    assert context.restart
    fresh = model_reply(context.request_id, 4, policy_now_ns=T0 + 700 * MS)
    action = rig.session.complete(context, fresh, rig.now + 30 * MS)
    assert action["metadata"]["reset"] is True and len(action["actions"]["qpos"]) == 4


def test_stop_and_go_is_always_immediate(ring):
    """Keep stop-and-go immediate and without a prior."""
    rig = Rig(ring, FakeModel(prior=True), inference_mode="stop-and-go")
    assert rig.session.mode == "immediate"
    first, _ = rig.step(T0)
    rig.adopt(first.request_id, T0 + 10 * MS, 1.0, rows=10, received_ns=T0 + 10 * MS)
    # Nothing is asked while the chunk is played, nor from an observation that shows it.
    rig.now = T0 + 100 * MS
    assert rig.prepare(T0 + 30 * MS) is None
    rig.complete(first.request_id, T0 + 46 * MS)
    assert rig.prepare(T0 + 46 * MS) is None
    context, action = rig.step(T0 + 90 * MS)
    assert context.restart and "prior" not in context.wire
    assert action["metadata"]["reset"] is True
    assert action["timestamps_ns"][0] == 0


def test_a_new_episode_resets_and_restarts_but_a_prompt_change_continues(ring):
    """Reset the model only for what it cannot see; the prompt is in every request."""
    rig = Rig(ring)
    context, _ = rig.step(T0)
    assert context.reset and context.wire["obs"]["prompt"] == "task"
    rig.adopt(context.request_id, T0, 1.0)
    context, action = rig.step(T0 + 1, prompt="another task")
    assert context.wire["obs"]["prompt"] == "another task"
    assert not context.reset and not context.wire["reset"]
    assert not context.restart and not action["metadata"]["reset"]
    # An observation without a prompt is sent with an empty one, not the last one seen.
    context, _ = rig.step(T0 + 2, prompt=None)
    assert context.wire["obs"]["prompt"] == ""
    context, action = rig.step(T0 + 3, episode_attempt_id="next", prompt="another task")
    assert context.wire["reset"] and context.restart and action["metadata"]["reset"]


def test_reset_is_resent_until_a_reply_is_completed(ring):
    """A discarded (stale) reply leaves the model reset pending."""
    rig = Rig(ring, FakeModel(horizon=3))
    assert rig.prepare(T0).reset  # reply dropped: complete() is never called
    second = rig.prepare(T0 + 1)
    assert second.reset
    rig.session.complete(second, model_reply(second.request_id, 3), T0 + 2)
    assert not rig.prepare(T0 + 3).reset


def test_a_request_without_a_reply_changes_nothing_but_the_record(ring):
    """The wait for a reply that never came is not a measured delay, and the reset stays due."""
    rig = Rig(ring, FakeModel(horizon=3))
    rig.start()
    estimate = rig.session.delay.value_ns
    lost = rig.prepare(T0 + 100 * MS)
    outcome = rig.session.unanswered(lost, "TimeoutError: timed out", T0 + 10_000 * MS)
    assert outcome["actions"] is None and rig.session.delay.value_ns == estimate
    row = pa.array([outcome["record"]], type=rig.session.record_type).to_pylist()[0]
    assert row["reply"] is None and row["decision"] == {
        "restart": False,
        "no_request_reason": None,
        "discard_reason": "no reply: TimeoutError: timed out",
    }
    assert row["observation"]["timestamp_ns"] == T0 + 100 * MS

    fresh = Rig(ring, FakeModel(horizon=3))
    first = fresh.prepare(T0)
    fresh.session.unanswered(first, "ConnectionRefusedError", T0 + MS)
    again = fresh.prepare(T0 + 1)
    assert again.reset and again.restart


def test_restart_is_repeated_until_the_executor_has_adopted_a_chunk(ring):
    """An empty reply, an unpublished one or an unanswered one leaves the arm at rest."""
    rig = Rig(ring, FakeModel(horizon=3))
    first = rig.prepare(T0)
    empty = rig.session.complete(first, model_reply(first.request_id), T0 + 1)
    assert empty["actions"] is None and empty["metadata"]["reset"] is False
    rig.session.sent(empty)
    second = rig.prepare(T0 + 2)
    assert second.restart and not second.reset  # the model reset was delivered
    action = rig.session.complete(second, model_reply(second.request_id, 3), T0 + 3)
    assert action["metadata"]["reset"] is True  # not yet adopted: still from rest
    third = rig.prepare(T0 + 4)
    assert third.restart
    rig.session.sent(
        rig.session.complete(third, model_reply(third.request_id, 3), T0 + 5)
    )
    rig.adopt(third.request_id, T0 + 5, 0.0, rows=10)
    assert not rig.prepare(T0 + 6).restart


def test_state_made_of_other_parts_than_the_card_declares_stops_the_node(ring):
    """The observation's arms and their sizes have to be the card's state and action parts."""
    rig = Rig(ring)
    with pytest.raises(ValueError, match="observation.state.parts"):
        rig.prepare(T0, state_part_sizes=[7, 7])
    with pytest.raises(ValueError, match="observation.state.parts"):
        rig.prepare(T0, state_parts=["left", "right"])
    with pytest.raises(ValueError, match="state_parts and state_part_sizes"):
        rig.prepare(T0, state_parts=None)


def test_error_reply_and_wrong_id(ring):
    """Stop on an error reply, a reply to another request or one without the runtime's timing."""
    rig = Rig(ring)
    context = rig.prepare(T0)
    with pytest.raises(RuntimeError, match="CUDA"):
        rig.session.complete(context, {"error": "CUDA out of memory"}, T0)
    with pytest.raises(RuntimeError, match="expected"):
        rig.session.complete(context, model_reply("other", 48), T0)
    untimed = model_reply(context.request_id, 48)
    untimed["debug"]["timing"]["sample_ms"] = (
        1.0  # a model's own numbers belong in the log
    )
    with pytest.raises(ValueError, match="debug.timing"):
        rig.session.complete(context, untimed, T0)


def test_record_of_every_reply(ring):
    """One record per reply, empty ones included: what was shown, decided and returned."""
    rig = Rig(ring, FakeModel(prior=True), rtc_takeover_tolerance_ms=50)
    first, one = rig.step(T0)
    rig.adopt(first.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
    rig.now = T0 + 200 * MS
    second, two = rig.step(T0 + 180 * MS)
    empty = rig.prepare(T0 + 190 * MS)
    three = rig.session.complete(empty, model_reply(empty.request_id), rig.now + 5 * MS)

    # Only what the executor reads goes downstream with the chunk.
    # The parts are the model card's: the executor splits every row by them.
    assert one["metadata"]["action_parts"] == ["right", "left"]
    assert one["metadata"]["action_part_sizes"] == [8, 8]
    assert set(one["metadata"]) == {
        "episode_attempt_id",
        "reset",
        "chunk_id",
        "action_parts",
        "action_part_sizes",
    }
    assert set(two["metadata"]) - set(one["metadata"]) == {
        "takeover_deadline_ns",
        "prior_chunk_id",
    }
    assert three["actions"] is None
    for action in (one, two, three):
        assert action["record_metadata"] == {"episode_attempt_id": "attempt"}
    # The record always fits the table type made from the card, whatever is missing.
    table = pa.array(
        [one["record"], two["record"], three["record"]], type=rig.session.record_type
    )
    assert [field.name for field in table.type] == [
        "observation",
        "prior",
        "timing",
        "decision",
        "reply",
        "policy_log",
    ]
    one, two, three = table.to_pylist()

    assert one["observation"] == {
        "id": 1,
        "timestamp_ns": T0,
        "prompt": "task",
        # The observer's own per-row source times, as JSON text.
        "image_source_timestamps": "{}",
        "state_source_timestamps": json.dumps(
            {"right": [T0 - 2 * MS], "left": [T0 - 3 * MS]}, separators=(",", ":")
        ),
    }
    assert one["prior"] is None
    assert one["decision"] == {
        "restart": True,
        "no_request_reason": None,
        "discard_reason": None,
    }
    assert one["timing"]["observation_received_ns"] == T0 + MS
    assert (
        one["timing"]["sent_ns"] == T0 and one["timing"]["received_ns"] == T0 + 50 * MS
    )
    assert one["timing"]["delay_estimate_ns"] is None
    assert one["timing"]["expected_takeover_ns"] is None
    assert set(one["timing"]["policy"]) == set(protocol.TIMING_KEYS)
    reply = one["reply"]
    assert reply["chunk_id"] == first.request_id and reply["policy_now_ns"] is None
    assert (reply["window_start"], reply["window_rows"]) == (0, 48)
    # Played from arrival, yet the record keeps every row's own time.
    assert [row["timestamp_ns"] for row in reply["actions"][:2]] == [T0, T0 + STEP]
    assert (
        len(reply["actions"]) == 48 and len(reply["actions"][0]["action"]["qpos"]) == 16
    )
    assert one["policy_log"] == "{}"

    assert two["decision"]["restart"] is False
    assert two["prior"] == second.prior
    assert two["prior"]["chunk_id"] == first.request_id and two["prior"]["frozen"] == 3
    assert len(two["prior"]["actions"]) == 33
    assert two["timing"]["expected_takeover_ns"] == second.takeover.expected_ns
    assert two["timing"]["delay_estimate_ns"] == 60 * MS
    assert two["timing"]["sent_ns"] == T0 + 200 * MS
    assert two["timing"]["received_ns"] == T0 + 250 * MS
    assert [row["timestamp_ns"] for row in two["reply"]["actions"]] == [
        T0 + 180 * MS + i * STEP for i in range(48)
    ]
    # Rows handed to the executor: where they start and how many.
    assert (two["reply"]["window_start"], two["reply"]["window_rows"]) == (0, 48)

    assert three["reply"] == {
        "chunk_id": empty.request_id,
        "policy_now_ns": None,
        "window_start": None,
        "window_rows": None,
        "actions": None,
    }
    assert three["decision"]["discard_reason"] == "the reply has no actions"
    assert json.loads(three["policy_log"]) == {"steps": 4}


def test_a_reply_that_is_not_executed_is_no_measured_delay(ring):
    """The delay is the one to the executor; a reply that never gets there says nothing of it."""
    rig = Rig(ring, FakeModel(origin_lag=1.0, horizon=4))
    first = rig.start()
    assert rig.session.delay.value_ns == 60 * MS
    # While the plan runs: a reply without actions, however quick.
    rig.now = T0 + 100 * MS
    empty = rig.prepare(T0 + 90 * MS)
    reply = model_reply(empty.request_id)
    assert rig.session.complete(empty, reply, rig.now + MS)["actions"] is None
    assert rig.session.delay.value_ns == 60 * MS
    # From rest: a reply with actions the node itself does not hand on, however slow.
    rig.complete(first.request_id, T0 + 500 * MS)
    rig.now = T0 + 620 * MS
    stale = rig.prepare(T0 + 600 * MS)
    reply = model_reply(stale.request_id, 4, policy_now_ns=T0 + 500 * MS)
    assert rig.session.complete(stale, reply, rig.now + 900 * MS)["actions"] is None
    assert rig.session.delay.value_ns == 60 * MS


def test_a_rejected_chunk_updates_the_delay_but_not_the_plan(ring):
    """Only an adopted chunk becomes the plan the prior is cut from."""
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
                "control_period_ns": 4 * MS,
            }
        ]
    )
    assert rig.session.plan.empty
    assert rig.session.delay.value_ns == 70 * MS


def test_the_plan_is_the_newest_receipts_alone(ring):
    """A receipt holds the trajectory around its takeover; the prior is read from it only."""
    rig = Rig(ring, FakeModel(prior=True))
    rig.start()
    rig.adopt("second", T0 + 100 * MS, 5.0, rows=100)
    rig.now = T0 + 200 * MS
    context, _ = rig.step(T0 + 180 * MS)
    assert (
        context.prior["chunk_id"] == "second"
        and context.takeover.plan_end_ns == T0 + 496 * MS
    )
    assert context.wire["prior"]["actions"]["qpos"][0][0] == pytest.approx(
        5.02, abs=1e-4
    )


def test_the_episodes_params_go_to_the_model(ring):
    """Without any the request has none, and the model is left to its defaults."""
    rig = Rig(ring)
    context, _ = rig.step(T0, params={"denoising_steps": 4})
    assert context.wire["params"] == {"denoising_steps": 4}
    rig.adopt(context.request_id, T0 + 60 * MS, 1.0, received_ns=T0 + 60 * MS)
    rig.now = T0 + 200 * MS
    context, _ = rig.step(T0 + 180 * MS)
    assert "params" not in context.wire
