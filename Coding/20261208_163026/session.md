# Coding 会话 20261208_163026

- 开始时间：2026-12-08 16:30:26 CST
- 工作说明：continue-real-dev-evidence
- 仓库：/home/aslam/sunrh/lift-v2
- 分支：feat/ruihong-lift-nsr
- 基线提交：39935f4f071026664ea2d1143b267c487d48662c

## 结果

进行中。

## Migration

- Exact GitHub baseline 39935f4, shallow Git checkout; original commit and tree verified locally and on server.
- Necessary Dev integration ported from old local commit 5657b2c only; old dirty experiments untouched.
- No GitHub push. New outputs/cache/tmp confined to this workspace.
- Existing dataset and earlier accepted output remain read-only at original locations.
- Prior training readiness NO-GO: missing interaction positives, route negatives and condition flips.

## Verification and next work

- 56 M2/source guard checks passed under existing c3-habitat environment. Initial one test depended on local-only docs JSON; replaced test oracle with executable RequestArm order, then all passed.
- Actual Habitat apt_5 smoke completed: 4 boundaries, 3 action segments, OPEN x1; current evidence and Replay roundtrip validated. outputs/dev_migration_door_v2/report.json. No training/checkpoint or held-out-suite evaluation.
- Existing 15 Dev boundaries revalidated read-only: outputs/previous_corpus_audit.json. Training still NO-GO (no reachable negatives, no interactable positives, no verified flips).
- Initial smoke used incompatible top-level train_spec format; recorded failure, rerun from accepted door run_config. Failed output removed after recording reason.
- Next: persistent entity conditions beyond active bindings; policy-visible interaction-positive evidence and real condition flips. Do not fabricate labels from execution outcomes.
- GitHub unchanged. New runtime helper workspace_env.sh sets import/cache/temp roots.
- SFTP source archive SHA256 b37f4a827912c01db1fa813868c1f4619ca791f2a962231bd1e7a7d9f7e2260c verified and deleted after extraction; exact shallow baseline retained.
