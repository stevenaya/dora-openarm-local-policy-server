"""Start, observation rollback and reset delivery."""

import pyarrow as pa

from conftest import make_metadata
from dora_openarm_local_policy_server import protocol
from dora_openarm_local_policy_server.config import Config
from dora_openarm_local_policy_server.execution import wait_for_execution
from dora_openarm_local_policy_server.fake_model import FakeModel
from dora_openarm_local_policy_server.main import (
    _new_prepare_state,
    _start_episode,
    _update_observation_generation,
)
from dora_openarm_local_policy_server.session import Session

T0 = 1_700_000_000_000_000_000


def observation(*ids):
    """Build an observation that only carries ids."""
    return pa.StructArray.from_arrays([pa.array(ids, type=pa.int64())], names=["id"])


def test_start_advances_generation_once_before_first_observation():
    """A command start and its first observation belong to one generation."""
    state = _new_prepare_state()

    assert _start_episode(state) == 1
    assert _update_observation_generation(observation(0, 0), state) == 1

    assert _start_episode(state) == 2
    assert _update_observation_generation(observation(0, 0), state) == 2


def test_latest_observation_id_decrease_is_reset_fallback():
    """A decreasing latest observation ID starts a fallback generation."""
    state = _new_prepare_state()
    _start_episode(state)

    assert _update_observation_generation(observation(0, 10), state) == 1
    assert _update_observation_generation(observation(0, 11), state) == 1
    assert _update_observation_generation(observation(0, 0), state) == 2


def session():
    """Build a session for a model that takes no prior."""
    card = protocol.parse_handshake(FakeModel(horizon=3).handshake()).card
    return Session(Config(socket="unused", reset_gap=None), card, clock=lambda: T0)


def reply(context, rows):
    """Build a model reply with ``rows`` action rows."""
    return {"id": context.request_id, "actions": [[0.0] * 16] * rows}


def test_reset_is_resent_until_a_reply_is_completed():
    """A discarded (stale) reply leaves the model reset pending."""
    current = session()
    first = current.prepare(1, make_metadata(T0), "task", {}, [])
    assert first.reset_reason == "request"  # reply dropped: complete() is never called
    second = current.prepare(1, make_metadata(T0 + 1), "task", {}, [])
    assert second.reset_reason == "request"
    current.complete(second, reply(second, 3), T0 + 2)
    third = current.prepare(1, make_metadata(T0 + 3), "task", {}, [])
    assert third.reset_reason is None


def test_restart_is_consumed_only_by_published_actions():
    """An empty reply or an unpublished one does not use up the first-chunk restart."""
    current = session()
    first = current.prepare(1, make_metadata(T0), "task", {}, [])
    empty = current.complete(first, reply(first, 0), T0 + 1)
    assert empty["positions"] == [] and empty["metadata"]["reset"] is False
    current.sent(empty)
    second = current.prepare(1, make_metadata(T0 + 2), "task", {}, [])
    assert (
        second.restart and second.reset_reason is None
    )  # the model reset was delivered
    action = current.complete(second, reply(second, 3), T0 + 3)
    assert (
        action["metadata"]["reset"] is True
    )  # not yet published: still the first chunk
    third = current.prepare(1, make_metadata(T0 + 4), "task", {}, [])
    assert third.restart
    current.sent(current.complete(third, reply(third, 3), T0 + 5))
    fourth = current.prepare(1, make_metadata(T0 + 6), "task", {}, [])
    assert not fourth.restart


def test_the_next_request_always_waits_for_a_restart_chunk():
    """Without a prior only a restart chunk arms the gate: no plan exists before its receipt."""
    state = {"gated": False, "waiting_chunk": None}
    wait_for_execution(state, "aligned")
    assert state["waiting_chunk"] is None
    wait_for_execution(state, "restart", restart=True)
    assert state["waiting_chunk"] == "restart"
