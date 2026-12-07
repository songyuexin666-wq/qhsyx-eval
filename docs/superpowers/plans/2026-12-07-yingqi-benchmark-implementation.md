# Yingqi Benchmark Infrastructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver and run Li Yingqi's isolated S0/C1/C2/C5/C6, B1 benchmark preparation, strict audits, and K/latency tooling.
**Architecture:** Keep the existing Habitat/Dreamer pipeline. Add small shared audit/evaluation helpers, independent training/observation switches, a common legal menu oracle, and versioned suite specifications. Never claim formal independence when lineage evidence is missing.
**Tech Stack:** Python3.11, NumPy1.26.4, JAX0.4.33, existing Habitat worker environment; unittest, Git/SSH.
**Spec:** docs/superpowers/specs/2026-12-07-yingqi-benchmark-design.md

## Global Constraints

- All modifications and outputs stay under /home/aslam/workspaces/yingqi-ijcai2027-20261207. Shared datasets, checkpoints, Conda environments and other users' processes are read-only.
- Origin git@github.com:13825776683/IJCAI.git; branch codex/yingqi-infra-audit; base a7ee163. No push, shared-main merge, release tag or message to teammates.
- User approved B1: A is strict scene-disjoint; B is known-scene task/perturbation-disjoint and must never claim scene-disjoint. Defaults A60/B120; gamma=0.997 per decision segment; maximum64 segments; success requires existing TaskIR and95% per declared floor.
- New v2 runs start from scratch with newly generated auditable teacher data. Unused legacy5k/teacher-source/HPC lineage is outside scope; audit actual new inputs and explicit inheritance only. Prospective suite sealing precedes per-run post-training independence verification.
- Do not change reward, default skill behavior or expose simulator hidden state to policy. Controlled skill failure probability defaults0; B stress uses0.10 only for executable interactions before committing their effect.
- C123 semantic_set/semantic_action_v2 ABI and arbitrary candidate capacity remain intact. Legacy replay slots must not silently be reinterpreted under a reordered menu.
- Use PYTHONDONTWRITEBYTECODE=1, JAX_PLATFORMS=cpu for unit tests, cache/temp/log roots inside workspace. Learner=/home/aslam/anaconda3/envs/c3-dreamer/bin/python; worker=/home/aslam/c3/bin/c3-habitat-python. Existing pytest and pure-Python dependencies copied from Habitat into workspace/tools/test-python allow learner pytest without changing shared environments. Run learner pytest with --ignore for test_semantic_candidate_integration.py, test_dreamerv3_environment.py, test_world_model_observations.py (PyTorch fixtures); run these three files in Habitat separately.
- Each task follows RED→GREEN with real arrays/files. Use Ponytail/Karpathy: minimum complete change, inspect callers, no test-only production hooks. Follow root AGENTS.md and append concise session evidence; agents own separate Coding session records.

## Review Focus

- A renamed scene/path alias, task-only exclusion or omitted teacher/ancestor cannot pass strict scene audit (Task1).
- Recompressed or differently chunked identical trajectories and reset identities must still collide; partial lineage must fail closed (Task1).
- Latest may change or old checkpoints be deleted while evaluating; results must identify bytes actually loaded (Task2).
- History-derived aggregate features, restored state and BC0/resume paths must respect switches without semantic ABI drift (Task3).
- An incomplete exhaustive menu, first-call GPU compilation, invalid coalition or silent asset skip cannot yield a credible profiling/benchmark result (Tasks4–5).

---

### Task 1: C5 independent audit v2 and pre-model gates

**Files:** Modify graph_scorer/scripts/prepare_c3_independent_holdout.py, evaluate_c3_world_model.py, evaluate_c3_policy.py, train_c3_dreamerv3_official.py; create graph_scorer/scripts/c3_holdout_audit.py; tests graph_scorer/tests/test_holdout_audit_v2.py; adapt existing audit fixtures in test_dreamerv3_environment.py.
**Interfaces:** c3_holdout_audit exposes validate_independence(manifest, *, required_scope='scene_disjoint') returning audited record or raising ValueError; normalized_trajectory_fingerprint(arrays) returns versioned digest; audit_sources(...) recursively resolves explicit training specs/replay/source runs/teacher datasets and records coverage. finalize keeps existing required arguments, adds scope and explicit provenance inputs without accepting unknown evidence as verified. Existing v1 data may be read as legacy but cannot pass formal v2 gate.
- [ ] Write real tiny NPZ tests: same scene/different variant rejected for A; recompression/key-order/storage-stepid/chunk-boundary duplication caught; teacher/ancestor overlap or missing required lineage rejected; valid disjoint fixture verified under recorded scope; v1 verified string not enough; task renaming not a new task; unsafe paths and malformed manifests rejected.
- [ ] Run tests with learner -m unittest test_holdout_audit_v2 -v; verify expected failures before implementation, log RED.
- [ ] Implement canonical scene identity with actual effective _scene_pool specs and file identity, structural TaskIR identity for B, true reset identities, array-content fingerprints across episode/replay chunks using is_first/is_last/successors, recursive fork_origin/source_datasets provenance. Preserve byte hashes; record audit version, evidence paths/hashes and coverage. Reject absent evidence rather than silently ignoring corrupt JSON/NPZ or empty roots. Use bounded streaming and no unbounded all-replay concatenation.
- [ ] Connect score/evaluate/verify_frozen_holdout gates before agent/JAX initialization; required scope derived explicitly from suite, defaultstrictA. Ensure source evidence/tampered certificates cannot pass from a copied status string alone. Do not let B task scope satisfy A.
- [ ] Run focused new/existing audit tests and full learner pytest suite once plus Habitat PyTorch integration, recording pre-existing failures explicitly. Self-review, commit task-owned files and session. Expected focused tests PASS and no hidden skips.

### Task 2: C1 immutable checkpoint and episode metrics

**Files:** Create graph_scorer/scripts/c3_evaluation_contract.py; modify evaluate_c3_policy.py/evaluate_c3_world_model.py/summarize_c3_policy_evaluation.py; tests test_evaluation_contract_v2.py. Keep collect_c3_teacher.py/collect_c3_crossfloor.py make_agent callers compatible.
**Interfaces:** pin_checkpoint(run, output, checkpoint_id=None) returns record with fixed id, immutable path and agent SHA256; make_agent accepts optional pinned record without breaking current callers. episode_metrics_v2 record retains legacy return_ alias and adds schema, discounted_return, undiscounted_return, discount_gamma, actual scene/variant/reset/condition/initial-observation/data/config/code/checkpoint identity and physical ledger totals.
- [ ] Write tests: rewards[1,2,3] yield1+0.997*2+0.997**2*3; changed latest after pin leaves same bytes/id; incomplete or modified checkpoint rejected; priority baseline needs no checkpoint; legacy make_agent caller remains usable; summary handles v2 and rejects mixed gamma/suite/checkpoint evidence.
- [ ] Run focused tests, observe RED; pin selected completed checkpoint in an output-owned immutable snapshot (do not trust shared keep=1 directory longevity), load with Checkpoint.load(path=...,keys=['agent']), verify before and after load, and report the same record at end.
- [ ] Accumulate both returns and ledger metrics once, write episode_metrics_v2.jsonl plus existing consumer compatibility, compare reset initial observation against frozen source and fail before action if mismatched; consume Task1 gate. Openloop scoring selects the configured actor class consistently with make_agent, records actual horizon valid counts, and uses null/undefined rather than zero for metrics with no valid windows (short successful episodes cannot supply h20 evidence).
- [ ] Run focused tests plus affected legacy consumers and full learner pytest suite once plus Habitat PyTorch integration. Expected focused PASS, fresh code IDs/hash match. Self-review and commit with session evidence.

### Task 3: C2 sampling/BC and C6 orthogonal memory

**Files:** Modify train_c3_dreamerv3_official.py, deploy/dreamer/run_teacher_bc_short.sh, raw_graph.py, adaptive_history.py, habitat factory/provider and decision/snapshot plumbing as required; tests test_teacher_bc_runner.py, test_memory_switches_v2.py and existing traversed topology tests.
**Interfaces:** independent teacher_sampling_enabled Boolean CLI/config, teacher_bc_scale float; three independent observation controls include_history/include_topology/adaptive_history_enabled with documented legacy aliases, fixed tensor shapes. Unknown/unsupported semantic teacher replay must fail explicitly rather than silently reverting slot contracts.
- [ ] Write and RED-run tests for all sampling/BC combinations, BC>0→0 resume and missing schema; adaptiveFalse40-row history with early elevator event returns only last32; all history/topology switch combinations; disabled history removes history-derived robot/team/frontier/portal features while topology can remain; restore respects configured flags.
- [ ] Separate selector from loss, stable manifest audit fields and migration; retain valid legacy caller behavior and explicit semantic import boundary. Propagate controls through correct factory layers, zero appropriate model features without changing shared planner menus; pure recent-window path when adaptive disabled. Keep old memory_ablation documented as combined alias and reject contradictory explicit controls.
- [ ] Handle ReplicaCAD asset errors fail-closed: missing mandatory files/objects are surfaced and recorded, not silently dropped. Do not patch unrelated task priority/reward contracts without tracing the actual generator.
- [ ] Run focused tests and full learner pytest suite once plus Habitat PyTorch integration; self-review callers, record boundaries and commit.

### Task 4: strict legal menu and K/latency profiler

**Files:** Modify planning/action_space.py with shared strict untruncated enumeration; create scripts/profile_c3_latency_and_menu.py; tests test_menu_profile_v2.py, existing action-space/semantic ABI tests.
**Interfaces:** reusable legal menu iterator/enumerator with atoms-per-robot=None for oracle, explicit max_candidates cap that fails/marks incomplete; all online/oracle plans pass validate_plan_action. menu contract version recorded. Profiler outputs JSON for K8/16/32/64, full-set completion/candidate counts/miss fractions and exclusive timing sample median/p95 with device/warmup/synchronization metadata.
- [ ] Write and RED-run counterexamples: incomplete hard coalition rejected; online/oracle same untruncated legal set; rare interaction retained; target diversity and actual route distance affect truncation deterministically; cap cannot report complete; GPU asynchronous output synchronized outside timed setup and warmup excluded; percentile calculations on known samples.
- [ ] Reuse legal_atomic_assignments/build_plan_from_members semantics, avoid repeated expensive recomputation inside every combination; interaction coverage then target diversity and distance, stable hash tie-break. Retain status quo. Explicitly version reordered menus and prevent silent legacy slot replay reuse.
- [ ] Provide CPU fixture smoke and optional real snapshot/worker+checkpoint profiling. For actualGPU mode initialize each Kshape separately, sync trees, separate compile/reset from steady-state. Count atom-pruning and K-pruning losses separately; nested timings cannot be summed as disjoint.
- [ ] Run focused suite and full learner pytest suite once plus Habitat PyTorch integration; write results/menu_profile_cpu_smoke.json under workspace from actual invocation. Self-review and commit.

### Task 5: B1 suite preparation, physical QA and handoff

**Files:** Create focused suite preparation/QA entry scripts and tests (use c3_benchmark_suites.py and tests/test_benchmark_suites_v1.py); change Habitat skill failure adapter only as needed and tested; docs/yingqi/HANDOFF.md, versioned protocol/manifests under workspace. Reuse existing scene_pool, worker, TaskIR and reference tools.
**Interfaces:** deterministic namespace seeds, A60 with10new scenes×2tasks×3reset; B120 with5scene blocks×2new task programs×3reset×4conditions. Bprofiles default;miss0.35;delay5;interaction-failure0.10, all other noise unchanged. Default failure0 preserves behavior, failure returns real receipt without physical effect. Candidate asset paths and derived files resolve under read-only source or workspace, never modify source assets.
- [ ] Write and RED-run tests for deterministic pairing/separate RNG streams, exact quotas, no scene/TaskIR rename novelty, all four profiles, injected failure leaves world state unchanged but counts attempt/cost, zero-probability legacy parity, missing assets/insufficient qualified scenes cannot silently shrink suite.
- [ ] B scene candidates are apt_0/apt_2/apt_3/apt_4 and g1_simple_two_floor_elevator (known in project development/history, not a claim that every selected model trained there). Door programs: open→inspect→close and open→inspect→close→open. Elevator programs:0→1→0→1 and0→1→0→1→0. Use unique source_task_id/target IDs for repeated legs; each semantic label occurs once in NL; schema priority<=3. g1_dynamic has no current facility bindings and is not a substitute. Build these concrete B task programs and validate normalized task signatures against all available training/teacher ancestry, not old split_floor/tool_return renamed. Preserve default rewards/success definitions; Bknown-scene scope is explicit.
- [ ] Inspect22new MP3D candidate houses, perform load/navmesh/object/G1-body-reachability QA using existing Habitat, record deterministic acceptance/rejection reasons. Screen by physics only, never learned-policy scores. Record prospective scratch/new-teacher input contracts and run Task1 audit where actual completed new-run evidence exists; formal per-run verification waits for new checkpoints/replay. Unused old5k ancestry must not block prospective sealing; missing actual required evidence cannot be marked verified.
- [ ] Run3real smoke episodes and record wallclock/GPU/memory/disk; run CPU profiling and a real synchronized GPU sample when resources permit without killing other jobs. Generate/check hash manifests, audit counterexamples and commands; formal frozen test scores wait for team's new trained checkpoints.
- [ ] Run focused tests plus the capability-split learner/Habitat pytest wrappers (unittest discovery misses pytest functions), classify missing-environment skips vs failures. Write exact artifact paths, completed criteria, unresolved external dependencies, integration commands and cross-owner boundaries to HANDOFF/session. Commit; do not push/tag/merge or send teammate messages.
