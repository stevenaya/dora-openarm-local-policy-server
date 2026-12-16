"""Time bookkeeping owned by the policy node: delay estimate, old trajectory, row times.

Everything here is plain arithmetic on integer nanoseconds of this machine's
wall clock. No sockets, no Dora, no model.
"""

from dataclasses import dataclass

import numpy as np

# How much already-executed trajectory to keep behind the newest plan.
_HISTORY_NS = 5_000_000_000


class DelayEstimate:
    """Request-to-executor delay: first sample, then a 0.9 / 0.1 moving average."""

    def __init__(self):
        """Start without an estimate."""
        self.value_ns = None
        self._replace_next = False

    def parameters_changed(self):
        """Inference parameters changed: the next sample replaces the estimate."""
        self._replace_next = True

    def update(self, sample_ns):
        """Fold one measured delay into the estimate."""
        if sample_ns < 0:
            return
        if self.value_ns is None or self._replace_next:
            self.value_ns = float(sample_ns)
        else:
            self.value_ns = 0.9 * self.value_ns + 0.1 * sample_ns
        self._replace_next = False


class Timeline:
    """The trajectory the executor is following, stitched from its adopted plans."""

    def __init__(self):
        """Start empty."""
        self.clear()

    def clear(self):
        """Forget every plan (new episode)."""
        self.times = np.empty(0, dtype=np.int64)
        self.positions = None
        self.chunk_id = ""

    @property
    def empty(self):
        """Whether no plan has been adopted yet."""
        return self.times.size == 0

    @property
    def end_ns(self):
        """Time of the last planned row."""
        return int(self.times[-1])

    def next_command_ns(self, time_ns):
        """First time at or after ``time_ns`` at which the executor sends a command.

        An upsampling executor commands on a fixed grid, the multiples of its
        control period, and starts a new plan on a grid point. A plan that does
        not lie on such a grid leaves ``time_ns`` as it is.
        """
        if self.times.size < 2:
            return time_ns
        period = int(self.times[-1] - self.times[-2])
        if period <= 0 or int(self.times[-1]) % period:
            return time_ns
        return -(-time_ns // period) * period

    def adopt(self, chunk_id, timestamps_ns, positions):
        """Append a newly adopted plan; rows of older plans at or after its start are dropped."""
        times = np.asarray(timestamps_ns, dtype=np.int64)
        positions = np.asarray(positions, dtype=np.float32)
        if times.size == 0 or positions.ndim != 2 or len(positions) != times.size:
            raise ValueError("Execution plan needs one timestamp per position row")
        if not self.empty and self.positions.shape[1] == positions.shape[1]:
            keep = (self.times < times[0]) & (self.times >= times[0] - _HISTORY_NS)
            times = np.concatenate((self.times[keep], times))
            positions = np.concatenate((self.positions[keep], positions))
        self.times, self.positions = times, positions
        self.chunk_id = chunk_id

    def sample(self, times_ns):
        """Read the trajectory at ``times_ns``; only the times it covers.

        Before the first plan the arms were holding still, so times earlier than
        the first row read as that row. Returns None when the first time lies
        after the last planned row.
        """
        times = np.asarray(times_ns, dtype=np.int64)
        if self.empty or times[0] > self.times[-1]:
            return None
        query = times[times <= self.times[-1]] - self.times[0]
        source = (self.times - self.times[0]).astype(np.float64)
        return np.stack(
            [
                np.interp(query, source, self.positions[:, column])
                for column in range(self.positions.shape[1])
            ],
            axis=-1,
        ).astype(np.float32)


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
        raise ValueError(f"Reply dt_ns has {len(offsets)} entries for {rows} action rows")
    if any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Reply dt_ns must be strictly increasing")
    return offsets


def scaled(offsets_ns, time_scale):
    """Stretch the offsets about the observation time by ``time_scale``."""
    if time_scale == 1.0:
        return list(offsets_ns)
    result = [round(value * time_scale) for value in offsets_ns]
    if any(b <= a for a, b in zip(result, result[1:])):
        raise ValueError(
            "time_scale collapses two action rows onto the same nanosecond"
        )
    return result


def rows_before(times_ns, instant_ns):
    """Rows of a chunk that lie before ``instant_ns`` and will not be executed."""
    return int(np.searchsorted(np.asarray(times_ns, dtype=np.int64), instant_ns, side="left"))


@dataclass(frozen=True)
class Handoff:
    """What the executor is told about one chunk."""

    start: int  # first row handed over
    row_timestamps_ns: list  # one per handed-over row


def handoff(
    mode, offsets_ns, *, origin_ns, start_ns=None, expected_ns=None, window_size=None
):
    """Select the rows to hand over and give each its time.

    Rows meant for before ``start_ns`` are left out. ``window_size`` bounds the
    rows that follow the one in force at the expected takeover (``expected_ns``),
    or the first row handed over when no takeover is expected.

    - ``aligned``: absolute times; the executor takes over on arrival, or at the
      first row's time when that is still ahead, and skips what is already past.
    - ``immediate``: times from 0; the executor plays from the first row on arrival.
    """
    rows = len(offsets_ns)
    absolute = [origin_ns + offset for offset in offsets_ns]
    start = 0 if start_ns is None else min(rows_before(absolute, start_ns), rows - 1)
    first = start
    if mode == "aligned" and expected_ns is not None:
        first = max(start, int(np.searchsorted(absolute, expected_ns, side="right")) - 1)
    end = rows if window_size is None else min(rows, first + int(window_size))
    if mode == "immediate":
        base = offsets_ns[start]
        return Handoff(start, [offset - base for offset in offsets_ns[start:end]])
    return Handoff(start, absolute[start:end])
