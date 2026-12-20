"""Delay estimate, the running plan and row times."""

import pytest

from dora_openarm_local_policy_server import timing

MS = 1_000_000


def test_delay_estimate_first_sample_then_average():
    """Initialise from the first sample, average after."""
    delay = timing.DelayEstimate()
    assert delay.value_ns is None
    delay.update(100 * MS)
    assert delay.value_ns == 100 * MS
    delay.update(200 * MS)
    assert delay.value_ns == pytest.approx(110 * MS)
    delay.update(-5)  # clocks can disagree; a negative sample is ignored
    assert delay.value_ns == pytest.approx(110 * MS)


def test_plan_reads_only_covered_times_of_the_newest_adoption():
    """Read only the times the plan covers; a new adoption replaces the plan whole."""
    plan = timing.Plan()
    assert plan.sample([0], ["qpos"]) is None
    rows = [[float(i)] * 2 for i in range(26)]
    plan.adopt(
        "a",
        [1000 * MS + i * 4 * MS for i in range(26)],
        {"qpos": rows, "torque": [[-value for value in row] for row in rows]},
    )
    assert plan.end_ns == 1100 * MS and plan.chunk_id == "a"
    asked = [value * MS for value in (1010, 1040, 1070, 1100, 1130)]
    times, values = plan.sample(asked, ["qpos", "torque"])
    assert times.tolist() == asked[:4]  # nothing past the end
    assert values["qpos"].shape == (4, 2)
    assert values["qpos"][:, 0] == pytest.approx([2.5, 10.0, 17.5, 25.0])
    assert values["torque"][:, 1] == pytest.approx([-2.5, -10.0, -17.5, -25.0])
    # Unevenly spaced times are read as they are.
    _, values = plan.sample([1010 * MS, 1012 * MS, 1060 * MS], ["qpos"])
    assert list(values) == ["qpos"]
    assert values["qpos"][:, 0] == pytest.approx([2.5, 3.0, 15.0])
    assert plan.sample([1101 * MS], ["qpos"]) is None
    _, early = plan.sample([value * MS for value in (990, 1020, 1050, 1080)], ["qpos"])
    assert early["qpos"][:, 0] == pytest.approx(
        [0.0, 5.0, 12.5, 20.0]
    )  # the pose was held before
    # A field the plan was not made of cannot be shown to the model.
    assert plan.sample([1010 * MS], ["qpos", "qvel"]) is None
    # The receipt of the next adoption brings the rows around its takeover itself.
    plan.adopt("b", [1050 * MS, 1150 * MS], {"qpos": [[100.0, 100.0], [200.0, 200.0]]})
    assert plan.chunk_id == "b" and plan.end_ns == 1150 * MS
    _, values = plan.sample([1040 * MS, 1100 * MS, 1150 * MS], ["qpos"])
    assert values["qpos"][:, 0] == pytest.approx([100.0, 150.0, 200.0])
    plan.clear()
    assert plan.empty and plan.chunk_id == ""


def test_plan_rejects_fields_of_unequal_length():
    """Every field needs one row per timestamp."""
    with pytest.raises(ValueError):
        timing.Plan().adopt("a", [1, 2], {"qpos": [[0.0]]})
    with pytest.raises(ValueError):
        timing.Plan().adopt("a", [1, 2], {"qpos": [[0.0], [1.0]], "torque": [[0.0]]})
    with pytest.raises(ValueError):
        timing.Plan().adopt("a", [], {"qpos": []})


def test_lagged_observation_time():
    """Go whole requests back; a fraction lies between two observations, linear in time."""
    seen = [1000, 900, 700]  # newest first
    assert timing.lagged_ns(seen, 0) == 1000
    assert timing.lagged_ns(seen, 1.0) == 900
    assert timing.lagged_ns(seen, 0.5) == 950
    assert timing.lagged_ns(seen, 1.25) == 850
    # With fewer requests than the lag reaches back, the oldest.
    assert timing.lagged_ns(seen, 5.0) == 700
    assert timing.lagged_ns([1000], 1.5) == 1000


def test_expected_takeover_is_rounded_up_to_the_executor_command_grid():
    """Round up to the control period the executor reports; without one, not at all."""
    assert [timing.next_command_ns(t, 4_000) for t in (20_000, 20_001, 23_999)] == [
        20_000,
        24_000,
        24_000,
    ]
    assert timing.next_command_ns(70_500, None) == 70_500


def test_row_offsets_from_card_reply_and_playback_rate():
    """Take row offsets from the card's rate and offset, its list, or the reply; then pace them."""
    assert timing.declared_offsets_ns(hz=1e8, horizon=3) == [0, 10, 20]
    # Row 0 one interval after the observation, or half an interval before it.
    assert timing.declared_offsets_ns(hz=1e8, offset=1.0, horizon=3) == [10, 20, 30]
    assert timing.declared_offsets_ns(hz=1e8, offset=-0.5, horizon=3) == [-5, 5, 15]
    assert timing.declared_offsets_ns(dt_ns=(-4, 0, 30)) == [-4, 0, 30]
    assert timing.declared_offsets_ns() is None
    assert timing.reply_offsets_ns([7, 12, 30], 3) == [7, 12, 30]
    for bad in ([0, 5], [0, 5, 5], [3, 2, 1]):
        with pytest.raises(ValueError):
            timing.reply_offsets_ns(bad, 3)
    # Half speed: twice as long between rows. Double speed: half as long.
    assert timing.played_at([10, 20, 30], 0.5) == [20, 40, 60]
    assert timing.played_at([10, 20, 30], 2.0) == [5, 10, 15]
    with pytest.raises(ValueError, match="collapses"):
        timing.played_at([0, 1], 10.0)


def test_rows_before_counts_the_rows_that_will_not_be_executed():
    """Count the rows before an instant; a row exactly on it is not one of them."""
    times = [0, 10, 20, 30]
    assert timing.rows_before(times, 15) == 2
    assert timing.rows_before(times, 20) == 2
    assert timing.rows_before(times, -5) == 0
    assert timing.rows_before(times, 500) == 4
    assert timing.rows_before([0, 3, 40], 5) == 2  # uneven spacing


def test_handoff_modes():
    """Select rows and times for aligned and immediate hand-over."""
    offsets = [0, 10, 20, 30, 40]
    whole = timing.handoff("aligned", offsets, origin_ns=1000)
    assert whole.start == 0 and whole.row_timestamps_ns == [
        1000,
        1010,
        1020,
        1030,
        1040,
    ]
    # Rows meant for before ``start_ns`` are left out.
    skipped = timing.handoff("aligned", offsets, origin_ns=1000, start_ns=1010)
    assert skipped.start == 1 and skipped.row_timestamps_ns == [1010, 1020, 1030, 1040]
    # The size counts from the row in force at the expected takeover, not from row 0.
    sized = timing.handoff(
        "aligned", offsets, origin_ns=1000, expected_ns=1025, window_size=2
    )
    assert sized.start == 0 and sized.row_timestamps_ns == [1000, 1010, 1020, 1030]
    unexpected = timing.handoff("aligned", offsets, origin_ns=1000, window_size=2)
    assert unexpected.row_timestamps_ns == [1000, 1010]
    now = timing.handoff(
        "immediate", offsets, origin_ns=1000, start_ns=1030, expected_ns=1035
    )
    assert now.start == 3 and now.row_timestamps_ns == [0, 10]
    # Rows meant for before the origin are never handed over; the next one starts the chunk.
    early = [-15, -5, 5, 15]
    assert timing.handoff("aligned", early, origin_ns=1000).row_timestamps_ns == [
        1005,
        1015,
    ]
    played = timing.handoff("immediate", early, origin_ns=1000)
    assert played.start == 2 and played.row_timestamps_ns == [0, 10]
    # A boundary past the chunk still hands over its last row.
    late = timing.handoff("aligned", offsets, origin_ns=1000, start_ns=5000)
    assert late.start == 4 and late.row_timestamps_ns == [1040]
