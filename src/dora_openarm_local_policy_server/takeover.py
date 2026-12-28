"""How a new chunk takes over the plan the executor is running.

Before the model is asked: when the takeover is expected, how many rows will
have been executed by then, what the model is shown of the running plan, or
why nothing is asked at all. After the reply: which rows are handed to the
executor, the time of each, and until when the executor may take them.

Plain arithmetic on integer nanoseconds of this machine's wall clock. What is
specific to a model that takes the running plan as a prior is all in
``follow_plan`` and ``deadline_ns``.
"""

from dataclasses import dataclass

import numpy as np

# A row this close before the skip boundary counts as on it.
_SKIP_SLACK_NS = 1_000

# Why nothing is asked while a plan runs.
NO_ESTIMATE = "no delay estimate yet"
TOO_LATE = "a new chunk could not arrive before its end"
STOPPED = "the previous task's plan is stopped first"


@dataclass
class Takeover:
    """How one chunk is placed in time, as decided when it is requested."""

    origin_ns: int  # the instant the rows' offsets count from
    # When the chunk is expected to take over the running plan; None when
    # nothing says so, and for a chunk asked for at rest.
    expected_ns: int | None = None
    start_ns: int | None = None  # rows before this are left out (action_skip_ms)
    plan_end_ns: int | None = None  # the running plan's last row
    frozen: int = 0  # leading rows that lie before the chunk starts to be executed
    # The running plan at the chunk's row times, ``(times, {field: rows})``:
    # what a model with a prior is shown.
    sampled: tuple | None = None


def next_command_ns(time_ns, period_ns):
    """First time at or after ``time_ns`` at which the executor sends a command.

    With a control rate the executor commands on the multiples of its control
    period and starts a new plan on one of them. ``period_ns`` is what its
    receipts report; None when it has no control rate.
    """
    if not period_ns:
        return time_ns
    return -(-time_ns // period_ns) * period_ns


def expected_takeover_ns(config, sent_ns, estimate, period_ns):
    """When a chunk asked for at ``sent_ns`` is expected to be taken over.

    The executor starts the plan on its next command after the arrival.
    """
    # Integer arithmetic: a float cannot hold epoch nanoseconds exactly.
    return next_command_ns(
        sent_ns + round(estimate + config.takeover_margin_ms * 1e6), period_ns
    )


def replace_plan(*, config, plan, period_ns, origin_ns, sent_ns, estimate):
    """Place a new task's first chunk, which does not go on from the running plan.

    It is played from its first row on arrival. Returns the takeover and, when the
    plan has to be stopped before the model is asked, why: in stop-and-go, and
    when the chunk is not known to come before the plan ends.
    """
    takeover = Takeover(origin_ns=origin_ns, plan_end_ns=plan.end_ns)
    if config.inference_mode == "stop-and-go" or estimate is None:
        return takeover, STOPPED
    takeover.expected_ns = expected_takeover_ns(config, sent_ns, estimate, period_ns)
    late = takeover.expected_ns >= takeover.plan_end_ns
    return takeover, STOPPED if late else None


def follow_plan(
    *, config, card, timed, offsets_ns, plan, period_ns, origin_ns, sent_ns, estimate
):
    """Place a new chunk against the running plan.

    ``origin_ns`` is the instant the chunk's row offsets (``offsets_ns``; None
    when every reply brings its own) count from, ``plan`` the executor's
    running plan, ``period_ns`` its control period and ``estimate`` the delay
    estimate. ``timed`` says whether the chunk has an expected takeover at all.
    Returns the takeover and, when no chunk could take over in time, why.
    """
    takeover = Takeover(origin_ns=origin_ns)
    if config.action_skip_ms:
        # A fixed cut of the chunk's head: the rows executed less than this long
        # after row 0's reference, the observation the model was given. Counted
        # from the origin, so nothing that moves the origin changes the rows; in
        # execution time, so a slower playback cuts fewer of them.
        # Compared to the microsecond: 3 rows at 30 Hz are 100 ms.
        takeover.start_ns = (
            takeover.origin_ns + round(config.action_skip_ms * 1e6) - _SKIP_SLACK_NS
        )
    if config.rtc_manual_frozen_ms is not None:
        # Told, not estimated: the chunk takes over this long after its origin.
        takeover.expected_ns = takeover.origin_ns + round(
            config.rtc_manual_frozen_ms * 1e6
        )
    elif timed and estimate is not None:
        takeover.expected_ns = expected_takeover_ns(
            config, sent_ns, estimate, period_ns
        )
    expected = takeover.expected_ns
    if card.wants_prior and expected is None:
        # Nothing says how much of the plan will have been executed.
        return takeover, NO_ESTIMATE
    if timed:
        # A chunk taken over after the plan has ended would start from a pose
        # the arm left behind. The executor rejects it; do not compute it.
        takeover.plan_end_ns = plan.end_ns
        if expected is not None and expected >= takeover.plan_end_ns:
            return takeover, TOO_LATE
    if offsets_ns is None:
        return takeover, None  # Every reply brings its own times.
    times = [takeover.origin_ns + offset for offset in offsets_ns]
    # The chunk starts to be executed at the later of the two; the rows before
    # that are what the model is told will have been executed.
    earliest = max(
        (value for value in (expected, takeover.start_ns) if value is not None),
        default=None,
    )
    if earliest is not None:
        takeover.frozen = rows_before(times, earliest)
    if card.wants_prior:
        if takeover.frozen < len(times):
            takeover.sampled = plan.sample(times, card.action_fields)
        if takeover.sampled is None:
            return takeover, "every row of a new chunk would be frozen"
    return takeover, None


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


def deadline_ns(takeover, first_row_ns, *, with_prior, tolerance_ms):
    """Until when the executor may take over a chunk; None for no limit.

    The end of the running plan: a chunk taken over after it would start from
    a pose the arm has left behind. A chunk computed from a prior is tied to
    the rows it was told are frozen, so it is also limited to ``tolerance_ms``
    after the takeover it expected; the executor takes over no earlier than
    the first handed-over row's time.
    """
    deadline = takeover.plan_end_ns
    if with_prior and tolerance_ms is not None:
        deadline = min(
            deadline,
            max(takeover.expected_ns, first_row_ns) + round(tolerance_ms * 1e6),
        )
    return deadline
