"""Execution feedback and fresh-observation gates.

Call these helpers while holding the node's input condition lock.
"""

import pyarrow as pa


def reset_execution(state):
    """Forget the previous attempt's receipts, pending chunk and observation boundary."""
    state.update(waiting_chunk=None, observation_after_ns=None, receipts=[])


def fresh_observation(state, metadata):
    """Require an observation assembled strictly after terminal feedback."""
    after = state.get("observation_after_ns")
    return after is None or int(metadata["timestamp"]) > after


def wait_for_execution(state, chunk_id, restart=False):
    """Arm the feedback gate before publishing a nonempty action chunk.

    A restart chunk is always waited for: until the executor has answered it
    there is no plan to time the next chunk against.
    """
    if state.get("gated") or restart:
        state["waiting_chunk"] = chunk_id


def accept_receipt(state, event):
    """Queue an executor receipt for the request thread and release a matching gate.

    The executor publishes a receipt for every chunk it adopts or rejects.
    Asynchronous inference continues once the waited chunk is adopted or
    rejected; a stop-and-go chunk only once it is completed or rejected.
    """
    attempt = event["metadata"].get("episode_attempt_id")
    if not state["active"] or attempt != state["attempt_id"]:
        return
    value = event["value"]
    receipt = value[0].as_py() if len(value) else None
    if not receipt:
        return
    state["receipts"].append(receipt)
    waiting = state.get("waiting_chunk")
    if waiting is None or receipt.get("chunk_id") != waiting:
        return
    if state.get("stop_and_go"):
        if receipt.get("status") not in {"completed", "rejected"}:
            return
        if receipt.get("timestamp_ns") is None:
            return  # Never reuse a buffered observation without a completion boundary.
        boundary = value[0]["timestamp_ns"].cast(pa.int64()).as_py()
        state["observation_after_ns"] = boundary
        state["latest"] = None
    state["waiting_chunk"] = None
