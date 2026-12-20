# dora-openarm-local-policy-server

OpenArm's caller-side policy control. The node keeps the latest observation,
paces requests, talks to a model over a Unix socket or HTTP, and decides
everything about execution: resets, when a new chunk takes over, which rows go
to the executor, and what the model is shown of the trajectory being executed.
The model only predicts.

- For a model on this machine (`socket`) observations travel through a
  shared-memory ring and the message carries their description; for a model on
  another machine (`url`) their bytes follow the message, sent by HTTP.
  Messages are msgpack.
- Settings come from the experiment file's `policy_node` section, passed whole
  as JSON in `POLICY_NODE`.
- The node neither blends nor filters commands; that remains in the executor.
- At every Start the node tells the observer, on `observer_config`, which
  cameras and which image and state history the model reads.
- The node writes no file. Each request is published on `record` for the recorder,
  and the model card travels with the `ready` status.

See [serving](docs/serving.md) for the settings, the message layout (protocol 5),
takeover timing and the executor contract.

## Running without a real model

`fake_model.py` is a stand-in that speaks the same protocol, checks every request
strictly and answers with a hold-still trajectory:

```bash
python -m dora_openarm_local_policy_server.fake_model --socket-path /dev/shm/fake.socket --prior
```

## Stop-and-go

Set `policy_node.inference_mode: stop-and-go` (with `action_skip_ms: 0`).
Every chunk is played from its first row on arrival, and the next request waits
for the executor's `completed` receipt of the previous chunk and then for an
observation newer than it. No timeout switches back to asynchronous inference.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
Copyright 2026 Enactic, Inc.

All participation follows our [Code of Conduct](CODE_OF_CONDUCT.md).
