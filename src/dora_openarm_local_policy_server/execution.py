"""Executor receipts as the reader thread sees them.

Call these helpers while holding the node's input condition lock.
"""


def reset_execution(state):
    """Forget the previous attempt's receipts and the chunk being waited for."""
    state.update(waiting_chunk=None, receipts=[])


def accept_receipt(state, event):
    """Queue an executor receipt for the request thread; release the gate on an answer.

    The receipts themselves are read by the session. Here only the gate is
    kept: no request is sent while the executor has not answered the chunk
    named in ``waiting_chunk``.
    """
    attempt = event["metadata"].get("episode_attempt_id")
    if not state["active"] or attempt != state["attempt_id"]:
        return
    value = event["value"]
    receipt = value[0].as_py() if len(value) else None
    if not receipt:
        return
    state["receipts"].append(receipt)
    if receipt.get("chunk_id") == state.get("waiting_chunk"):
        state["waiting_chunk"] = None
