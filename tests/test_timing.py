"""Delay estimate, stitched trajectory and row times."""

import numpy as np
import pytest

from dora_openarm_local_policy_server import timing

MS = 1_000_000


def test_delay_estimate_first_sample_then_average_then_override():
    """Initialise from the first sample, average after, replace after a parameter change."""
    delay = timing.DelayEstimate()
    assert delay.value_ns is None
    delay.update(100 * MS)
    assert delay.value_ns == 100 * MS
    delay.update(200 * MS)
    assert delay.value_ns == pytest.approx(110 * MS)
    delay.parameters_changed()
    delay.update(40 * MS)
    assert delay.value_ns == 40 * MS
    delay.update(-5)  # clocks can disagree; a negative sample is ignored
    assert delay.value_ns == 40 * MS


def test_timeline_resamples_only_covered_rows_and_stitches_plans():
    """Resample only covered rows and keep earlier rows when a new plan takes over."""
    line = timing.Timeline()
    assert line.sample(0, 10 * MS) is None
    first = {
        "chunk_id": "a",
        "row_timestamps_ns": [1000 * MS + i * 4 * MS for i in range(26)],
        "positions": [[float(i)] * 2 for i in range(26)],
    }
    line.adopt(first)
    line.adopt(first)  # a repeated receipt changes nothing
    assert line.end_ns == 1100 * MS and line.chunk_id == "a"
    rows = line.sample(1010 * MS, 30 * MS)
    assert rows.shape == (4, 2)  # 1010, 1040, 1070, 1100; nothing past the end
    assert rows[:, 0] == pytest.approx([2.5, 10.0, 17.5, 25.0])
    assert line.sample(1010 * MS, 30 * MS, max_rows=2).shape == (2, 2)
    assert line.sample(1101 * MS, 30 * MS) is None
    early = line.sample(990 * MS, 30 * MS)  # before the first plan the pose was held
    assert early[:, 0] == pytest.approx([0.0, 5.0, 12.5, 20.0])
    # A plan adopted at 1050 replaces the old rows from there on, keeps the ones before.
    line.adopt(
        {
            "chunk_id": "b",
            "row_timestamps_ns": [1050 * MS, 1150 * MS],
            "positions": [[100.0, 100.0], [200.0, 200.0]],
        }
    )
    assert line.chunk_id == "b" and line.end_ns == 1150 * MS
    rows = line.sample(1040 * MS, 10 * MS)
    assert rows[0, 0] == pytest.approx(10.0) and rows[1, 0] == pytest.approx(100.0)
    assert rows[-1, 0] == pytest.approx(200.0)


def test_timeline_rejects_mismatched_plan():
    """Reject a plan whose rows and times differ in number."""
    with pytest.raises(ValueError):
        timing.Timeline().adopt({"row_timestamps_ns": [1, 2], "positions": [[0.0]]})


def test_row_offsets_from_card_reply_and_scale():
    """Take row offsets from the card rate or the reply, scaled for execution."""
    assert timing.row_offsets_ns(3, interval_ns=10) == [0, 10, 20]
    assert timing.row_offsets_ns(3, reply_dt_ns=[0, 5, 30], interval_ns=10) == [
        0,
        5,
        30,
    ]
    assert timing.row_offsets_ns(3, interval_ns=10, time_scale=2.0) == [0, 20, 40]
    with pytest.raises(ValueError, match="No action timing"):
        timing.row_offsets_ns(3)
    for bad in ([0, 5], [1, 2, 3], [0, 5, 5]):
        with pytest.raises(ValueError):
            timing.row_offsets_ns(3, reply_dt_ns=bad)


def test_frozen_rows_rounds_up():
    """Round the frozen-row count up and never below zero."""
    assert timing.frozen_rows(105, 0, 10) == 11
    assert timing.frozen_rows(100, 0, 10) == 10
    assert timing.frozen_rows(-5, 0, 10) == 0


def test_handoff_modes():
    """Select rows and times for timed, aligned and immediate hand-over."""
    offsets = [0, 10, 20, 30, 40]
    timed = timing.handoff(
        "timed", offsets, origin_ns=1000, takeover_ns=1025, window_size=2
    )
    assert timed.start == 2 and timed.row_timestamps_ns == [1020, 1030]
    assert timed.takeover_timestamp_ns == 1025  # passed on unrounded
    aligned = timing.handoff("aligned", offsets, origin_ns=1000, window_start=1)
    assert aligned.start == 1 and aligned.row_timestamps_ns == [1010, 1020, 1030, 1040]
    assert aligned.takeover_timestamp_ns is None
    now = timing.handoff("immediate", offsets, origin_ns=1000, window_start=3)
    assert (
        now.start == 3
        and now.row_timestamps_ns == [0, 10]
        and now.takeover_timestamp_ns is None
    )
    late = timing.handoff("timed", offsets, origin_ns=1000, takeover_ns=5000)
    assert late.start == 4 and late.row_timestamps_ns == [1040]
    early = timing.handoff("timed", offsets, origin_ns=1000, takeover_ns=900)
    assert early.start == 0 and np.all(np.diff(early.row_timestamps_ns) > 0)
