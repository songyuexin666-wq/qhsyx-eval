# Independent Holdout Protocol

The training run may continue without a holdout, but a formal evaluation must
use a holdout that passes the independence audit. Collection and evaluation are
separate steps:

```bash
export PYTHONPATH="$PWD/graph_scorer:$PWD/graph_scorer/scripts"

python graph_scorer/scripts/evaluate_c3_world_model.py collect \
  --worker-python "$HABITAT_PYTHON" \
  --worker-spec frozen_spec.json \
  --output "$HOLDOUT" \
  --episodes 10 --seed 20270015 --max-segments 64

python graph_scorer/scripts/prepare_c3_independent_holdout.py \
  --dataset "$HOLDOUT" \
  --training-spec training_spec.json \
  --training-seed 20260915 \
  --training-replay "$TRAINING_REPLAY"
```

The training spec must explicitly exclude every holdout scene or task variant.
The audit checks the episode file hashes, unique reset seeds, different train
and test seeds, and every file hash found under the training Replay roots. It
then writes `independence.status=verified` and recomputes `frozen_sha256`.

Use the gate on every checkpoint evaluation:

```bash
python graph_scorer/scripts/evaluate_c3_world_model.py score \
  --run "$RUN" --dataset "$HOLDOUT" --output "$OPENLOOP" \
  --batch-size 2 --platform cuda --require-independent

python graph_scorer/scripts/evaluate_c3_policy.py \
  --run "$RUN" --dataset "$HOLDOUT" --worker-spec frozen_spec.json \
  --worker-python "$HABITAT_PYTHON" --upstream third_party/dreamerv3 \
  --output "$CLOSEDLOOP" --method actor --action-selection greedy \
  --policy-platform cpu --episodes 10 --max-segments 64 \
  --require-independent
```

The closed-loop summary reports overall completion with a 95% Wilson interval,
per-skill success/trial/rate/interval, coverage, return, and decision counts.
A high completion rate with a wide interval, few skill trials, or a weak
PLACE/PICK rate is not a reliable generalization conclusion. The report must
always include the checkpoint id and `frozen_sha256`.
