"""Executor receipts as the reader thread sees them.

Call these helpers while holding the node's input condition lock.
"""


def reset_execution(shared):
    """Forget the previous attempt's receipts and the chunk the executor owes an answer to."""
    shared.unanswered_chunk = None
    shared.receipts = []


def read_receipt(value):
    """Turn one receipt message into a dict; None for an empty message.

    The plan of an adoption is handed on as ``(times, {field: rows})`` arrays,
    read from the message's columns rather than row by row.
    """
    if not len(value):
        return None
    columns = {field.name: value.field(field.name) for field in value.type}
    plan = columns.pop("plan", None)
    receipt = {name: column[0].as_py() for name, column in columns.items()}
    if plan is not None:
        rows = plan.flatten()
        times = rows.field("timestamp_ns").to_numpy(zero_copy_only=False)
        action = rows.field("action")
        receipt["plan"] = (
            times,
            {
                field.name: action.field(field.name)
                .flatten()
                .to_numpy(zero_copy_only=False)
                .reshape(len(times), -1)
                for field in action.type
            },
        )
    return receipt


def accept_receipt(shared, event):
    """Queue an executor receipt for the request thread; release the gate on an answer.

    The receipts themselves are read by the session. Here only the gate is
    kept: no request is sent while the executor has not answered the chunk
    named in ``unanswered_chunk``.
    """
    attempt = event["metadata"].get("episode_attempt_id")
    if not shared.active or attempt != shared.attempt_id:
        return
    receipt = read_receipt(event["value"])
    if not receipt:
        return
    shared.receipts.append(receipt)
    if receipt.get("chunk_id") == shared.unanswered_chunk:
        shared.unanswered_chunk = None
