#!/usr/bin/env bash
# Retrain the demo model (v2), export it to Ollama, compare answers, and restart the demo on it.
# Run on Capo-Bot from medical-marvels-green-ai/ inside the training venv. About an hour:
#   prepare ~1 min, train ~30 min, export ~15 min, answer check ~10 min.
# The website demo shows "unavailable" while this runs, because training needs the whole GPU.
#
#   MEDIPREDICT_GATEWAY_KEY=... bash scripts/retrain_v2.sh 2>&1 | tee runs/retrain-v2.log
#
# Without MEDIPREDICT_GATEWAY_KEY the bridge is not restarted; the last lines print the command.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/finetune_qwen3_8b_qlora_v2.json
NEW=medipredict-qwen3-8b-medquad-v2
OLD=medipredict-qwen3-8b-medquad-4k

# Use the training venv even if it wasn't activated in this login.
if [ -z "${VIRTUAL_ENV:-}" ]; then
  for v in .venv ../.venv ~/medipredict-qwen3-training/.venv; do
    if [ -f "$v/bin/activate" ]; then . "$v/bin/activate"; echo "using venv $v"; break; fi
  done
fi
if ! command -v python >/dev/null; then
  echo "No 'python' found. Activate the training venv first (source <path>/.venv/bin/activate)."; exit 1
fi
python -c "import torch, transformers, peft" 2>/dev/null || { echo "This Python lacks torch/transformers/peft: wrong venv?"; exit 1; }
case "${MEDIPREDICT_GATEWAY_KEY:-}" in
  ""|PASTE_KEY|*PASTE*) echo "Set MEDIPREDICT_GATEWAY_KEY to the real key from Atlas's secrets.env (not the placeholder)."; exit 1;;
esac

echo "[1/6] stopping the demo bridge and unloading Ollama models"
pkill -f "server/bridge.py" || true
for m in $(ollama ps | awk 'NR>1 {print $1}'); do ollama stop "$m" || true; done
sleep 3

echo "[2/6] preparing v2 training data"
python scripts/prepare_medquad.py --config "$CFG"

echo "[3/6] training (QLoRA, 4,000 examples, 1 epoch)"
python scripts/train.py --config "$CFG" --max-train 4000 --output-dir runs/qwen3-8b-medquad-v2

echo "[4/6] exporting to Ollama as $NEW"
python scripts/export_to_ollama.py --config "$CFG" --llama-cpp ~/llama.cpp \
  --convert-python ~/llama.cpp/.venv/bin/python --name "$NEW"

echo "[5/6] answer check: $NEW vs $OLD vs qwen3:8b"
python scripts/demo_quality_check.py --models "$NEW" "$OLD" qwen3:8b --out runs/demo-quality-v2.md
for m in $(ollama ps | awk 'NR>1 {print $1}'); do ollama stop "$m" || true; done

echo "[6/6] restarting the demo bridge on $NEW"
CMD="nohup python server/bridge.py --host 192.168.1.147 --model $NEW --modes route --keep-alive 5m --gateway-key \"\$MEDIPREDICT_GATEWAY_KEY\" > runs/bridge.out 2>&1 &"
if [ -n "${MEDIPREDICT_GATEWAY_KEY:-}" ]; then
  nohup python server/bridge.py --host 192.168.1.147 --model "$NEW" --modes route --keep-alive 5m \
    --gateway-key "$MEDIPREDICT_GATEWAY_KEY" > runs/bridge.out 2>&1 &
  sleep 2; echo "bridge started on $NEW"
else
  echo "MEDIPREDICT_GATEWAY_KEY not set; start the bridge with:"; echo "  $CMD"
fi
echo "Done. Read runs/demo-quality-v2.md and runs/qwen3-8b-medquad-v2/training_summary.json"
