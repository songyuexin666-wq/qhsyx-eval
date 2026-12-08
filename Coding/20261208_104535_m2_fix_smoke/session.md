# M2 persistent entity identity fix

- Base: 12398fb07c187302550c8b3b4e52f2735eccf52d; branch: feat/ruihong-lift-nsr.
- Use persistent entity identity and generation for cross-frame context keys;
  keep validating routing references against current evidence.
- Bump schema/context/evidence contracts to v2; reject legacy Replay mixing.
- Final local validation: 46 checks passed; no failures or skips.
- Data pipeline smoke passed: evidence adaptation, tensorization, Replay
  roundtrip, routing-reference rename and robot reorder, transition labels,
  and masked BCE consumption. One entity matched, six supervised cells.
- This smoke uses synthetic planning snapshots, not Habitat rollout or
  end-to-end Dreamer training. Tests and verification scripts remain local.
