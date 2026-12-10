#!/usr/bin/env bash
# Reproducible single-env RoboTwin eval for a LeRobot PI05 LoRA adapter.
set -euo pipefail

if (( $# < 2 || $# > 5 )); then
    echo "Usage: $0 DEPLOY_YAML RUN_TAG [MODEL_GPU=5] [SIM_GPU=4] [SEED_GROUP=-1]" >&2
    exit 2
fi

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
deploy_yaml="$1"
run_tag="$2"
model_gpu="${3:-5}"
sim_gpu="${4:-4}"
seed_group="${5:--1}"
python_bin="$root_dir/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python"
report_dir="${SIDNEY_REPORT_DIR:-$root_dir/outputs/sidney_pi05_bread_all_continue_800/reports}"
eval_args="${SIDNEY_EVAL_ARGS:-$root_dir/configs/sidney_pi05_bread_all_eval_args.txt}"

if [[ ! -f "$deploy_yaml" || ! -f "$eval_args" ]]; then
    echo "Missing deploy YAML or eval args file" >&2
    exit 1
fi
read -r port task_name < <("$python_bin" - "$deploy_yaml" <<'PY'
import sys, yaml
with open(sys.argv[1], encoding="utf-8") as stream:
    cfg = yaml.safe_load(stream)
print(cfg["port"], cfg["task_name"])
PY
)
if ss -ltn "( sport = :$port )" | rg -q LISTEN; then
    echo "Port $port is already in use" >&2
    exit 1
fi
mkdir -p "$report_dir"
for artifact in \
    "$report_dir/${run_tag}_server.log" \
    "$report_dir/${run_tag}_eval.log" \
    "$report_dir/${run_tag}_qpos.jsonl" \
    "$report_dir/${run_tag}_episodes.jsonl" \
    "$report_dir/${run_tag}_summary.json"; do
    if [[ -e "$artifact" ]]; then
        echo "Refusing to overwrite an existing evaluation artifact: $artifact" >&2
        exit 1
    fi
done
cd "$root_dir"

TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1 "$python_bin" -u \
    scripts/serve_sidney_pi05_lerobot.py --config "$deploy_yaml" --gpu "$model_gpu" \
    > "$report_dir/${run_tag}_server.log" 2>&1 &
server_pid=$!
cleanup() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for (( attempt=0; attempt<180; attempt++ )); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Policy server exited before ready; see ${run_tag}_server.log" >&2
        exit 1
    fi
    if ss -ltn "( sport = :$port )" | rg -q LISTEN; then
        ready=1
        break
    fi
    sleep 1
done
if (( ready == 0 )); then
    echo "Policy server did not listen on $port within 180 seconds" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="$sim_gpu"
source /home/catlab/miniconda3/etc/profile.d/conda.sh
conda activate RoboTwin
export EVAL_ENV_TYPE=sim
export ROBOTWIN_EVAL_ARGS_FILE="$eval_args"
export ROBOTWIN_PHYSICS_STABILITY=1
export ROBOTWIN_QPOS_TRACE_FILE="$report_dir/${run_tag}_qpos.jsonl"
export ROBOTWIN_BREAD_EPISODE_TRACE_FILE="$report_dir/${run_tag}_episodes.jsonl"

bash "$root_dir/XPolicyLab/utils/setup_env_client.sh" \
    "$root_dir/XPolicyLab/utils" "$deploy_yaml" RoboTwin "$port" RoboTwin \
    "$task_name" aloha_agilex Pi_05 "ckpt_name=$run_tag,action_type=joint" \
    "$root_dir" "$seed_group" "$sim_gpu" 127.0.0.1 ws \
    > "$report_dir/${run_tag}_eval.log" 2>&1

conda deactivate
"$python_bin" scripts/summarize_bread_eval.py \
    --episodes "$report_dir/${run_tag}_episodes.jsonl" \
    --qpos "$report_dir/${run_tag}_qpos.jsonl" \
    --commands "$report_dir/${run_tag}_stability.jsonl" \
    --output "$report_dir/${run_tag}_summary.json"
