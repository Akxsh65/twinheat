#!/usr/bin/env bash
# Health E1 reported run on rvcse (steps A-E), docs/health_monitoring_plan.md §0a item 13.
# Run inside tmux from any folder:
#   bash experiments/health_e1_rvcse.sh                 # μ predicted on GPU 2 (PCI order), default
#   GPU=0 bash experiments/health_e1_rvcse.sh           # another GPU
#   DEVICE=cpu bash experiments/health_e1_rvcse.sh      # no GPU at all (μ differs only by rounding)
# The run always uses the tag v3.1-health (6110bf5), never the commit this script is in.
# Never touches the team's existing checkout: it works in its own worktree or clone at
# $BASE/twinheat_health (same depth as the other checkouts, so ../../ckpt resolves).
# Stops at the first failed check, naming it. Safe to rerun: reuses the checkout and a matching μ.
set -euo pipefail

BASE=/media/rvcse22/CSERV/twinheat
DATA=$BASE/dataset_v1
WT=$BASE/twinheat_health
MU=$BASE/health_mu_test
TAG=v3.1-health
EXPECT=6110bf5
TEST_HASH_PREFIX=9e65756b08d6          # test-split hash recorded by E13 (experiments/results/e13)
GPU=${GPU:-2}
DEVICE=${DEVICE:-gpu}
[ "$DEVICE" = gpu ] || [ "$DEVICE" = cpu ] || { echo "DEVICE must be gpu or cpu, got $DEVICE"; exit 1; }
WORKERS=${WORKERS:-32}
LOG=/media/rvcse22/CSERV/health_e1_log.txt
REPLAY=/media/rvcse22/CSERV/health_replay_via.json
BUNDLE=/media/rvcse22/CSERV/health_e1_results.tgz

exec > >(tee -a "$LOG") 2>&1
echo "=== health E1 $(date -Is) on $(hostname)"
source "$BASE/venv311/bin/activate"

# ---------------------------------------------------------------- A. checkout + checks
if [ ! -d "$WT" ]; then
  SRC=""
  for d in "$BASE/twinheat" "$BASE/twinheat_q" "$BASE/twinheat_bw"; do
    if git -C "$d" rev-parse --git-dir >/dev/null 2>&1; then SRC=$d; break; fi
  done
  if [ -n "$SRC" ]; then
    echo "A: adding worktree from $SRC"
    git -C "$SRC" fetch origin --tags
    git -C "$SRC" worktree add --detach "$WT" "$TAG"
  else
    echo "A: no git checkout found, cloning"
    git clone https://github.com/Akxsh65/twinheat.git "$WT"
    git -C "$WT" checkout --detach "$TAG"
  fi
fi
cd "$WT"
[ "$(git rev-parse --short=7 HEAD)" = "$EXPECT" ] || { echo "A FAIL: HEAD is $(git rev-parse --short=7 HEAD), want $EXPECT"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "A FAIL: tree not clean"; git status --short; exit 1; }
grep -q '^provisional: false' config/health.yaml || { echo "A FAIL: config/health.yaml is provisional"; exit 1; }
for m in 1 2 3 4 5; do [ -f "$BASE/ckpt/m${m}_ft256/best.pt" ] || { echo "A FAIL: missing $BASE/ckpt/m${m}_ft256/best.pt"; exit 1; }; done
python -c "import numpy, scipy, pyamg, torch, matplotlib, pydantic, yaml, pandas"
if [ "$DEVICE" = gpu ]; then
  python -c "import torch; assert torch.cuda.is_available(), 'no CUDA: rerun with DEVICE=cpu'"
fi
TEST_HASH=$(python -c "import sys; from pathlib import Path; from models.normalise import dataset_hash; print(dataset_hash(Path(sys.argv[1]) / 'test'))" "$DATA")
case "$TEST_HASH" in "$TEST_HASH_PREFIX"*) ;; *) echo "A FAIL: test hash $TEST_HASH, want $TEST_HASH_PREFIX..."; exit 1;; esac
echo "A OK: $(git log -1 --oneline), test split ${TEST_HASH:0:12}"

# ---------------------------------------------------------------- B. FNO mean on the test split
REG_SHA=$(sha256sum models/registry.json | cut -d' ' -f1)
MU_USE=$(python - "$REG_SHA" "$TEST_HASH" "$MU" "$BASE/e13_mu" "$BASE/e13_mu_v34" "$BASE/e13_mu_v3" <<'PY'
import hashlib, json, sys
from pathlib import Path
reg, th, *dirs = sys.argv[1:]
for d in map(Path, dirs):
    try:
        m = json.loads((d / "mu_meta.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        continue
    if (m.get("split"), m.get("n"), m.get("N"), m.get("stage")) != ("test", 1000, 256, "ft256"):
        continue
    if m.get("registry_sha256") != reg or m.get("dataset_hash") != th:
        continue
    h = hashlib.sha256()
    with open(d / "mu.npy", "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    if h.hexdigest() == m.get("mu_sha256"):
        print(d)
        break
PY
)
if [ -z "$MU_USE" ]; then
  rm -rf "$MU"
  if [ "$DEVICE" = gpu ]; then
    echo "B: no matching μ, predicting on GPU $GPU (PCI order)"
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU \
      python -m experiments.e13_certificate predict --data "$DATA" --split test --out "$MU" --device cuda:0
  else
    echo "B: no matching μ, predicting on CPU"
    CUDA_VISIBLE_DEVICES="" \
      python -m experiments.e13_certificate predict --data "$DATA" --split test --out "$MU" --device cpu
  fi
  echo "$DEVICE" > "$MU/predicted_on.txt"
  MU_USE=$MU
fi
MU_DEV=$(cat "$MU_USE/predicted_on.txt" 2>/dev/null || echo unknown)
echo "B OK: μ from $MU_USE (predicted on: $MU_DEV)"; cat "$MU_USE/mu_meta.json"

E1=(python -m experiments.health_e1 --config config/health.yaml --source dataset
    --data "$DATA" --mu-dir "$MU_USE" --seed 0 --workers "$WORKERS"
    --kappa-accel cg --kappa-iters 60 --pointwise-accel cg --pointwise-iters 60)

# ---------------------------------------------------------------- C. smoke (40 boards)
rm -rf /tmp/health_smoke
time "${E1[@]}" --limit 40 --n-cal 20 --frames 10 --out /tmp/health_smoke
cat /tmp/health_smoke/health_tables.md
echo "C OK"

# ---------------------------------------------------------------- D. reported run (settings in docs/decisions.md)
rm -rf experiments/results/health_e1
time "${E1[@]}" --n-cal 300 --frames 50 --out experiments/results/health_e1 \
  --replay-out "$REPLAY" --replay-fault via_array_degraded
cat experiments/results/health_e1/health_tables.md
echo "D OK"

# ---------------------------------------------------------------- E. bundle (+ push if git can)
cp "$LOG" experiments/results/health_e1/run_log.txt
cp "$MU_USE/mu_meta.json" experiments/results/health_e1/mu_meta.json
echo "$MU_DEV" > experiments/results/health_e1/mu_predicted_on.txt
tar czf "$BUNDLE" experiments/results/health_e1 -C "$(dirname "$REPLAY")" "$(basename "$REPLAY")"
echo "E: bundle at $BUNDLE ($(du -h "$BUNDLE" | cut -f1))"
if git config user.email >/dev/null; then
  git switch -C m/health-e1-results
  git add experiments/results/health_e1
  git commit -m "Health E1 reported results (tag $TAG, commit $EXPECT)" || true
  GIT_TERMINAL_PROMPT=0 git push -u origin m/health-e1-results && echo "E OK: pushed m/health-e1-results" \
    || echo "E: push failed; copy the bundle to the laptop instead"
else
  echo "E: no git identity on rvcse; copy the bundle to the laptop instead"
fi
echo "=== done $(date -Is)"
