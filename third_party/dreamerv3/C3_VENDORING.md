# DreamerV3 vendored source

C3 starts from the tracked source of `https://github.com/danijar/dreamerv3.git`
at commit `e3f02248693a79dc8b0ebd62c93683888ddaccfe`. The MIT license is in
`LICENSE`. The vendored directory excludes upstream Git metadata.

The original commit, file-set digest, tracked count and 61 checked source
hashes in `files` remain in `deploy/dreamer/upstream_source.lock.json`.
C3 applies five local changes. Their exact SHA-256 values in
`project_modifications` replace only the matching entries at verification.

- `dreamerv3/configs.yaml` and `dreamerv3/main.py` pass Replay storage options.
- `embodied/core/chunk.py` and `embodied/core/replay.py` provide lossless
  resident storage, ordinary NPZ persistence and synchronized access.
- `embodied/core/streams.py` propagates Prefetch errors to the consumer and
  supports cooperative worker shutdown.

Training, collection and evaluation use the shared `verify_upstream` check.
Any deliberate runtime update must refresh the corresponding override and
the trainer's `RUNTIME_LOCK_SHA256` over the exact lock bytes. Training
records both the upstream commit and this runtime lock digest.
