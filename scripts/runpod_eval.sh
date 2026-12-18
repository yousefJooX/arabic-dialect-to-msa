#!/usr/bin/env bash
# Score a saved adapter on the full dev set: a 20-row preflight first (every code path,
# real BERTScore), then the full 5000 rows only if the preflight passed.
# Usage (on the pod): ADAPTER=/workspace/e2_full/adapter_epoch1 LABEL=epoch1 AUTO_STOP=1 bash scripts/runpod_eval.sh
set -u
PROJECT_DIR=/workspace/project
OUT=${OUT:-/workspace/e2_eval}
ADAPTER=${ADAPTER:?set ADAPTER}
LABEL=${LABEL:-epoch1}
mkdir -p "$OUT"
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR/src" HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO  # kernels is uninstalled; also covers BERTScore's from_pretrained

python scripts/eval_adapter.py --adapter "$ADAPTER" --out "$OUT/preflight" --label preflight \
    --rows-per-city 4 > "$OUT/preflight.log" 2>&1
status=$?
if [ $status -eq 0 ]; then
    python scripts/eval_adapter.py --adapter "$ADAPTER" --out "$OUT" --label "$LABEL" > "$OUT/$LABEL.log" 2>&1
    status=$?
fi
echo $status > "$OUT/exit_code"

if [ "${AUTO_STOP:-0}" = "1" ]; then
    export $(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | xargs)
    sleep "${STOP_GRACE_SECONDS:-600}"
    runpodctl stop pod "$RUNPOD_POD_ID"
fi
