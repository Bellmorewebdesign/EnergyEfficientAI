#!/usr/bin/env bash
# One v3 round on Capo-Bot: memory check -> train -> export -> demo eval vs base -> MCQ check.
# Needs the distilled data first (scripts/distill.py all). About 2.5 hours.
# The demo is offline meanwhile; the last step prints the command to restart it.
#
#   bash scripts/retrain_v3.sh 2>&1 | tee runs/retrain-v3.log
#
# Options (environment variables):
#   SEQ=768        train with a shorter max_seq_len if the memory check fails at 1024
#   NAME=v3b       name for this round (Ollama model medipredict-qwen3-8b-$NAME, eval results-$NAME)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/finetune_qwen3_8b_qlora_v3.json
NAME=${NAME:-v3}
MODEL=medipredict-qwen3-8b-$NAME
RUN=runs/qwen3-8b-distill-$NAME

if [ -z "${VIRTUAL_ENV:-}" ]; then
  for v in .venv ../.venv ~/medipredict-qwen3-training/.venv; do
    if [ -f "$v/bin/activate" ]; then . "$v/bin/activate"; echo "using venv $v"; break; fi
  done
fi
python -c "import torch, transformers, peft" || { echo "Training venv not active"; exit 1; }
[ -s data/prepared/distill_v3/train.jsonl ] || { echo "No distilled data: run scripts/distill.py all first"; exit 1; }

echo "[1/6] freeing the GPU"
pkill -f "server/bridge.py" || true
for m in $(ollama ps | awk 'NR>1 {print $1}'); do ollama stop "$m" || true; done
sleep 3

SEQ_ARG=""
if [ -n "${SEQ:-}" ]; then
  python - "$CFG" "$SEQ" <<'PY'
import json, sys
p, seq = sys.argv[1], int(sys.argv[2])
c = json.load(open(p)); c["training"]["max_seq_len"] = seq; json.dump(c, open(p, "w"), indent=2)
print(f"max_seq_len set to {seq}")
PY
fi

echo "[2/6] memory check on the longest examples"
python scripts/gpu_memory_probe.py --config "$CFG" || { echo "Memory check failed: rerun with SEQ=768"; exit 1; }

echo "[3/6] training"
python scripts/train.py --config "$CFG" --output-dir "$RUN"

echo "[4/6] exporting to Ollama as $MODEL"
python scripts/export_to_ollama.py --config "$CFG" --adapter "$RUN/adapter" --llama-cpp ~/llama.cpp \
  --convert-python ~/llama.cpp/.venv/bin/python --name "$MODEL"

echo "[5/6] demo eval: $MODEL vs qwen3:8b (base answers reused from the baseline run)"
mkdir -p results/eval/$NAME
# Reuse base Direct/Thinking answers from the baseline (same questions, seeds and prompts). Routed is redone,
# because the baseline's routed answers came from the older router.
if [ -f results/eval/baseline/answers.jsonl ] && [ ! -f results/eval/$NAME/answers.jsonl ]; then
  grep -e '"key": "qwen3:8b|direct|' -e '"key": "qwen3:8b|thinking|' results/eval/baseline/answers.jsonl \
    > results/eval/$NAME/answers.jsonl || true
  [ -f results/eval/baseline/judgments.jsonl ] && grep -e '"key": "qwen3:8b|direct|' -e '"key": "qwen3:8b|thinking|' \
    results/eval/baseline/judgments.jsonl > results/eval/$NAME/judgments.jsonl || true
fi
python scripts/eval_demo.py run --name "$NAME" --models qwen3:8b "$MODEL" --repeats 2
python scripts/eval_demo.py judge --name "$NAME"
python scripts/eval_demo.py report --name "$NAME" --base qwen3:8b --candidates "$MODEL" > runs/report-$NAME.txt
tail -n 40 runs/report-$NAME.txt

echo "[6/6] MCQ reasoning check (base vs $MODEL, both modes)"
for m in $(ollama ps | awk 'NR>1 {print $1}'); do ollama stop "$m" || true; done   # the judge may still hold the GPU
sleep 3
if [ -f data/router_dev/reasoning_check.json ]; then
  [ -f results/qwen3/base_reasoning_check/summary.csv ] || python scripts/qwen3_benchmark.py --questions data/router_dev/reasoning_check.json \
    --conditions quick,thinking --repeats 1 --out results/qwen3/base_reasoning_check
  python scripts/qwen3_benchmark.py --questions data/router_dev/reasoning_check.json --conditions quick,thinking \
    --repeats 1 --model "$MODEL" --out results/qwen3/${NAME}_reasoning_check
  python scripts/qwen3_compare.py results/qwen3/base_reasoning_check results/qwen3/${NAME}_reasoning_check --max-drop 0.03 \
    | tee runs/mcq-$NAME.txt
else
  echo "data/router_dev/reasoning_check.json not found: skipped (run scripts/prepare_router_dev.py)"
fi
echo "Done. Send runs/report-$NAME.txt and runs/mcq-$NAME.txt. Restart the demo (still on base qwen3:8b):"
echo '  nohup python3 server/bridge.py --host 192.168.1.147 --model qwen3:8b --modes route --keep-alive 5m --gateway-key "$MEDIPREDICT_GATEWAY_KEY" > runs/bridge.out 2>&1 &'
