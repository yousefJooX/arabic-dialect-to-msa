#!/usr/bin/env bash
# Run notebooks/06_sft_e2.ipynb headless on the pod with papermill.
# usage: RUN_MODE=sanity|full AUTO_STOP=0|1 bash scripts/runpod_run.sh
# AUTO_STOP=1 stops the pod STOP_GRACE_SECONDS after the run ends (success or failure),
# so a finished run never keeps billing; results stay on the /workspace volume.
set -u

PROJECT_DIR=/workspace/project
RUN_MODE="${RUN_MODE:-sanity}"
OUTPUT_DIR="/workspace/e2_${RUN_MODE}"
mkdir -p "$OUTPUT_DIR"

export RUN_MODE OUTPUT_DIR
export DATA_DIR="$PROJECT_DIR/data/processed"
export PYTHONPATH="$PROJECT_DIR/src"
export HF_HOME=/workspace/hf
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO  # kernels is uninstalled; also covers BERTScore's from_pretrained

cd "$PROJECT_DIR/notebooks"
rm -f "$OUTPUT_DIR/exit_code"
papermill 06_sft_e2.ipynb "$OUTPUT_DIR/06_sft_e2_executed.ipynb" --log-output -k python3 > "$OUTPUT_DIR/run.log" 2>&1
echo $? > "$OUTPUT_DIR/exit_code"

if [ "${AUTO_STOP:-0}" = "1" ]; then
    # ssh sessions do not inherit the pod's env; read the pod-scoped key and ID from PID 1
    export $(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | xargs)
    sleep "${STOP_GRACE_SECONDS:-1200}"
    runpodctl stop pod "$RUNPOD_POD_ID"
fi
