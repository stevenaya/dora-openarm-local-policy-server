"""Execution feedback and fresh-observation gates.

Call these helpers while holding the node's input condition lock.
"""

import pyarrow as pa


def reset_execution(state):
    """Forget the previous attempt's receipts, pending chunk and observation boundary."""
    state.update(waiting_chunk=None, observation_after_ns=None, plan_events=[])


def fresh_observation(state, metadata):
    """Require an observation assembled strictly after terminal feedback."""
    after = state.get("observation_after_ns")
    return after is None or int(metadata["timestamp"]) > after


def wait_for_execution(state, chunk_id):
    """Arm the feedback gate before publishing a nonempty action chunk."""
    if state.get("gated"):
        state["waiting_chunk"] = chunk_id


def accept_execution_plan(state, event):
    """Queue the executor's plan for the request thread and release a matching gate.

    The executor publishes a plan and a receipt for every chunk. Asynchronous
    inference continues once the waited chunk is adopted or rejected; a
    stop-and-go chunk only on its terminal feedback.
    """
    attempt = event["metadata"].get("episode_attempt_id")
    if not state["active"] or attempt != state["attempt_id"]:
        return
    value = event["value"]
    plan = value[0].as_py() if len(value) else None
    if not plan:
        return
    state["plan_events"].append(plan)
    waiting = state.get("waiting_chunk")
    if waiting is None or plan.get("sample_chunk_id") != waiting:
        return
    if state.get("stop_and_go"):
        status = plan.get("execution_status")
        if status not in {"completed", "rejected"}:
            return
        if status == "completed" and plan.get("chunk_id") != waiting:
            return
        field = (
            "completed_timestamp_ns"
            if status == "completed"
            else "feedback_timestamp_ns"
        )
        if plan.get(field) is None:
            return  # Never reuse a buffered observation without a completion boundary.
        boundary = value[0][field].cast(pa.int64()).as_py()
        state["observation_after_ns"] = boundary
        state["latest"] = None
    state["waiting_chunk"] = None
