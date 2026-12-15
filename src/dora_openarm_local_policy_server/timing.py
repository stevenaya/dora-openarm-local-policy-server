"""Time bookkeeping owned by the policy node: delay estimate, old trajectory, row times.

Everything here is plain arithmetic on integer nanoseconds of this machine's
wall clock. No sockets, no Dora, no model.
"""

from dataclasses import dataclass
import math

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
    """The trajectory the executor is following, stitched from its published plans."""

    def __init__(self):
        """Start empty."""
        self.clear()

    def clear(self):
        """Forget every plan (new episode)."""
        self.times = np.empty(0, dtype=np.int64)
        self.positions = None
        self.chunk_id = ""
        self._adopted = None

    @property
    def empty(self):
        """Whether no plan has been adopted yet."""
        return self.times.size == 0

    @property
    def end_ns(self):
        """Time of the last planned row."""
        return int(self.times[-1])

    def adopt(self, plan):
        """Append a newly adopted plan; rows of older plans at or after its start are dropped."""
        times = np.asarray(plan["row_timestamps_ns"], dtype=np.int64)
        positions = np.asarray(plan["positions"], dtype=np.float32)
        if times.size == 0 or positions.ndim != 2 or len(positions) != times.size:
            raise ValueError("Execution plan needs one timestamp per position row")
        key = (plan.get("chunk_id", ""), int(times[0]), times.size)
        if key == self._adopted:
            return  # Receipts repeat the active plan unchanged.
        self._adopted = key
        if not self.empty and self.positions.shape[1] == positions.shape[1]:
            keep = (self.times < times[0]) & (self.times >= times[0] - _HISTORY_NS)
            times = np.concatenate((self.times[keep], times))
            positions = np.concatenate((self.positions[keep], positions))
        self.times, self.positions = times, positions
        self.chunk_id = plan.get("chunk_id", "")

    def sample(self, start_ns, interval_ns, max_rows=None):
        """Resample from ``start_ns`` every ``interval_ns``; only rows the trajectory covers.

        Before the first plan the arms were holding still, so times earlier than
        the first row read as that row. Returns None when ``start_ns`` lies
        after the last planned row.
        """
        if self.empty or start_ns > self.times[-1]:
            return None
        rows = int((self.times[-1] - start_ns) // interval_ns) + 1
        if max_rows is not None:
            rows = min(rows, int(max_rows))
        query = (start_ns - self.times[0]) + np.arange(
            rows, dtype=np.int64
        ) * interval_ns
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


def row_offsets_ns(rows, *, reply_dt_ns=None, interval_ns=None, time_scale=1.0):
    """Execution-time offset of every action row relative to row 0.

    A reply's own ``dt_ns`` wins over the card's frequency. The result is the
    model's spacing multiplied by ``time_scale``.
    """
    if reply_dt_ns is not None:
        offsets = [int(value) for value in reply_dt_ns]
        if len(offsets) != rows:
            raise ValueError(
                f"Reply dt_ns has {len(offsets)} entries for {rows} action rows"
            )
        if offsets[0] != 0 or any(b <= a for a, b in zip(offsets, offsets[1:])):
            raise ValueError("Reply dt_ns must start at 0 and be strictly increasing")
    elif interval_ns is not None:
        offsets = [index * interval_ns for index in range(rows)]
    else:
        raise ValueError(
            "No action timing: the model card declares no action.hz and the reply has no dt_ns"
        )
    if time_scale == 1.0:
        return offsets
    scaled = [round(value * time_scale) for value in offsets]
    if any(b <= a for a, b in zip(scaled, scaled[1:])):
        raise ValueError(
            "time_scale collapses two action rows onto the same nanosecond"
        )
    return scaled


def frozen_rows(takeover_ns, origin_ns, interval_ns):
    """Rows of the new chunk that lie before ``takeover_ns`` and will not be executed."""
    return max(0, math.ceil((takeover_ns - origin_ns) / interval_ns))


@dataclass(frozen=True)
class Handoff:
    """What the executor is told about one chunk."""

    start: int  # first row handed over
    row_timestamps_ns: list  # one per handed-over row
    takeover_timestamp_ns: int | None = None


def handoff(
    mode, offsets_ns, *, origin_ns, takeover_ns=None, window_start=0, window_size=None
):
    """Select the rows to hand over and give each its time.

    - ``timed``: absolute times; the first row is the last one at or before the
      takeover instant, which is passed on unrounded.
    - ``aligned``: absolute times counted from the origin; the executor switches
      on arrival and skips what is already past.
    - ``immediate``: times from 0; the executor plays from the first row on arrival.
    """
    rows = len(offsets_ns)
    if mode == "timed":
        absolute = [origin_ns + offset for offset in offsets_ns]
        start = max(0, int(np.searchsorted(absolute, takeover_ns, side="right")) - 1)
    else:
        start = min(int(window_start), rows - 1)
    end = rows if window_size is None else min(rows, start + int(window_size))
    if mode == "immediate":
        base = offsets_ns[start]
        return Handoff(start, [offset - base for offset in offsets_ns[start:end]])
    times = [origin_ns + offset for offset in offsets_ns[start:end]]
    return Handoff(start, times, int(takeover_ns) if mode == "timed" else None)
