#!/bin/bash
# Test 2b control — feasibility + makespan, no per-constraint penalty, on the
# completed-epoch checkpoint. Same budget as the V7 arm.
#
# Every earlier RL run started from step 9,800, which was selected on
# evaluation loss. Step 14,406 is the end of the same epoch and reaches 47.74 %
# valid against 43.30 %, so the question is whether the reward still adds a gap
# improvement once it starts from the better point. Same budget as before:
# 2,000 records, 500 updates.
cd /home/user/Documents/Starjob
source venv-grpo/bin/activate
source /home/user/Documents/Starjob/grpo_jssp/_cuda_env.sh
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export VLLM_USE_FLASHINFER_SAMPLER=0

ROOT=/home/user/Documents/Starjob
RUNS=$ROOT/grpo_jssp/runs
LOGS=$ROOT/logs/test2b_v2
SFT_CKPT=$ROOT/output_alpha32_r32_seq8192_b1_ga8_ep1/checkpoint-14406
SUMMARY=$LOGS/summary.log
mkdir -p "$LOGS"
say() { echo "=== $(date '+%F %T') $*" | tee -a "$SUMMARY"; }

name=full_lora_binmk_n2000_ckpt14406
if [ -d "$RUNS/$name/final_adapter" ]; then
  say "[$name] already done, skipping training"
else
  say "[$name] train start, from checkpoint-14406"
  python -u -m grpo_jssp.run train \
    --reward-mode binary_makespan --sft-checkpoint "$SFT_CKPT" \
    --max-records 2000 --max-steps 500 --run-name "$name" \
    >> "$LOGS/$name.log" 2>&1
  say "[$name] train end exit=$?"
fi

deactivate 2>/dev/null
source venv-vllm/bin/activate
export VLLM_USE_FLASHINFER_SAMPLER=0
if [ -d "$RUNS/$name/final_adapter" ]; then
  say "[eval grid] start"
  python -u evaluation/run_grid.py --models T2b-V2 --seeds 0 1 2 3 4 \
    --out grid_test2b_v2 >> "$LOGS/grid.log" 2>&1
  say "[eval grid] end exit=$?"
  python3 - >> "$SUMMARY" 2>&1 <<'PY'
import json, statistics as st, collections
rows=[json.loads(l) for l in open("grid_test2b_v2/results.jsonl")]
by=collections.defaultdict(list)
for r in rows: by[r["seed"]].append(r)
v=[100*sum(x["feasible"] for x in g)/len(g) for s,g in sorted(by.items())]
print("valid %% per seed:", [round(x,1) for x in v], "mean %.2f sd %.2f" % (st.mean(v), st.pstdev(v)))
g=[r["gap_pct"] for r in rows if r.get("gap_pct") is not None]
print("feasible with gap: %d  median gap %.2f" % (len(g), st.median(g)))
PY
else
  say "[eval grid] no adapter, skipped"
fi
say "test 2b done"
