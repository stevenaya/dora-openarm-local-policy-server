"""Time bookkeeping owned by the policy node: delay estimate, running plan, row times.

Everything here is plain arithmetic on integer nanoseconds of this machine's
wall clock. No sockets, no Dora, no model.
"""

from dataclasses import dataclass

import numpy as np


class DelayEstimate:
    """Request-to-executor delay: first sample, then a 0.9 / 0.1 moving average."""

    def __init__(self):
        """Start without an estimate."""
        self.value_ns = None

    def update(self, sample_ns):
        """Fold one measured delay into the estimate."""
        if sample_ns < 0:
            return
        if self.value_ns is None:
            self.value_ns = float(sample_ns)
        else:
            self.value_ns = 0.9 * self.value_ns + 0.1 * sample_ns


class Plan:
    """The trajectory the executor is following, as its newest ``adopted`` receipt reports it.

    One receipt holds all of it: what the old plan commanded before the
    takeover, then the new plan. Nothing is stitched together here.
    """

    def __init__(self):
        """Start empty."""
        self.clear()

    def clear(self):
        """Forget the plan (new episode)."""
        self.times = np.empty(0, dtype=np.int64)
        self.values = {}
        self.chunk_id = ""

    @property
    def empty(self):
        """Whether no plan has been adopted yet."""
        return self.times.size == 0

    @property
    def end_ns(self):
        """Time of the last planned row."""
        return int(self.times[-1])

    def adopt(self, chunk_id, timestamps_ns, values):
        """Replace the plan with a newly adopted one: ``{field: [rows, width]}``."""
        times = np.asarray(timestamps_ns, dtype=np.int64)
        values = {
            name: np.asarray(rows, dtype=np.float32) for name, rows in values.items()
        }
        if times.size == 0 or any(
            rows.ndim != 2 or len(rows) != times.size for rows in values.values()
        ):
            raise ValueError(
                "Execution plan needs one timestamp per row of every field"
            )
        self.times, self.values, self.chunk_id = times, values, chunk_id

    def sample(self, times_ns, fields):
        """Read ``fields`` of the trajectory at ``times_ns``; only the times it covers.

        Times earlier than the first row read as that row. Returns
        ``(times, {field: rows})``, or None when the first time lies after the
        last planned row or the plan lacks one of the fields.
        """
        times = np.asarray(times_ns, dtype=np.int64)
        if self.empty or times[0] > self.times[-1] or set(fields) - set(self.values):
            return None
        covered = times[times <= self.times[-1]]
        query = covered - self.times[0]
        source = (self.times - self.times[0]).astype(np.float64)
        return covered, {
            name: np.stack(
                [
                    np.interp(query, source, self.values[name][:, column])
                    for column in range(self.values[name].shape[1])
                ],
                axis=-1,
            ).astype(np.float32)
            for name in fields
        }


def lagged_ns(observations_ns, lag):
    """Observation time ``lag`` requests back; the fraction is linear in time.

    ``observations_ns`` lists the requests' observation times, newest first.
    With fewer requests than ``lag`` reaches back, the oldest.
    """
    lag = min(float(lag), len(observations_ns) - 1)
    whole = int(lag)
    if whole == lag:
        return int(observations_ns[whole])
    newer, older = observations_ns[whole], observations_ns[whole + 1]
    return int(newer) - round((lag - whole) * (int(newer) - int(older)))


def next_command_ns(time_ns, period_ns):
    """First time at or after ``time_ns`` at which the executor sends a command.

    With a control rate the executor commands on the multiples of its control
    period and starts a new plan on one of them. ``period_ns`` is what its
    receipts report; None when it has no control rate.
    """
    if not period_ns:
        return time_ns
    return -(-time_ns // period_ns) * period_ns


def interval_from_hz(hz):
    """Model interval in integer nanoseconds from the card's action frequency."""
    return round(1e9 / float(hz))


def declared_offsets_ns(*, hz=None, offset=0.0, horizon=None, dt_ns=None):
    """Offset of every action row from the observation time, as the card declares it.

    Evenly spaced rows: row ``i`` lies ``(offset + i)`` intervals after the
    observation. Otherwise the card lists the offsets itself. None when the card
    declares neither, so every reply has to bring its own times.
    """
    if dt_ns is not None:
        return [int(value) for value in dt_ns]
    if hz is None:
        return None
    interval = interval_from_hz(hz)
    return [round((offset + index) * interval) for index in range(horizon)]


def reply_offsets_ns(dt_ns, rows):
    """Check the times a reply gives for its own rows, relative to the observation."""
    offsets = [int(value) for value in dt_ns]
    if len(offsets) != rows:
        raise ValueError(
            f"Reply dt_ns has {len(offsets)} entries for {rows} action rows"
        )
    if any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Reply dt_ns must be strictly increasing")
    return offsets


def played_at(offsets_ns, playback_rate):
    """Offsets of the rows when played at ``playback_rate`` (0.5 = half speed)."""
    if playback_rate == 1.0:
        return list(offsets_ns)
    result = [round(value / playback_rate) for value in offsets_ns]
    if any(b <= a for a, b in zip(result, result[1:])):
        raise ValueError(
            "playback_rate collapses two action rows onto the same nanosecond"
        )
    return result


def rows_before(times_ns, instant_ns):
    """Rows of a chunk that lie before ``instant_ns`` and will not be executed."""
    return int(
        np.searchsorted(np.asarray(times_ns, dtype=np.int64), instant_ns, side="left")
    )


@dataclass(frozen=True)
class Handoff:
    """What the executor is told about one chunk."""

    start: int  # first row handed over
    row_timestamps_ns: list  # one per handed-over row


def handoff(
    mode, offsets_ns, *, origin_ns, start_ns=None, expected_ns=None, window_size=None
):
    """Select the rows to hand over and give each its time.

    Rows meant for before the origin, or before ``start_ns`` when that is given,
    are left out. ``window_size`` bounds the rows that follow the one in force
    at the expected takeover (``expected_ns``), or the first row handed over
    when no takeover is expected.

    - ``aligned``: absolute times; the executor takes over on arrival, or at the
      first row's time when that is still ahead, and skips what is already past.
    - ``immediate``: times from 0; the executor plays from the first row on arrival.
    """
    rows = len(offsets_ns)
    absolute = [origin_ns + offset for offset in offsets_ns]
    floor_ns = origin_ns if start_ns is None else max(origin_ns, start_ns)
    start = min(rows_before(absolute, floor_ns), rows - 1)
    first = start
    if mode == "aligned" and expected_ns is not None:
        first = max(
            start, int(np.searchsorted(absolute, expected_ns, side="right")) - 1
        )
    end = rows if window_size is None else min(rows, first + int(window_size))
    if mode == "immediate":
        base = offsets_ns[start]
        return Handoff(start, [offset - base for offset in offsets_ns[start:end]])
    return Handoff(start, absolute[start:end])
