#!/usr/bin/env bash
# Run the full pipeline with the epoch-1 checkpoint while epoch 2 keeps training.
set -euo pipefail
cd "$HOME/Downloads/Concept-Cloud-XAI"
cp models/bert_suicide_BCELoss_27June.pt models/bert_suicide_epoch1.pt
export SUICIDE_MODEL_PT=$PWD/models/bert_suicide_epoch1.pt
export SUICIDE_OUT=$PWD/outputs_epoch1
export TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$SUICIDE_OUT"
step() { echo "[$(date +%H:%M:%S)] $*"; }

step "extract activations"
python3 reproducao/extract_activations.py --batch-size 16 2>&1 | grep -v "%|"
step "cluster concepts (CPU)"
python3 reproducao/cluster_concepts.py 2>&1 | grep -v "%|"
step "TCAV scores"
python3 reproducao/tcav_scores.py --batch-size 4 2>&1 | grep -v "%|"
step "execute notebook (5-post inspection + evaluation)"
cd reproducao
jupyter nbconvert --to notebook --execute pipeline_suicide.ipynb \
  --output-dir "$SUICIDE_OUT" --output pipeline_suicide_epoch1.ipynb \
  --ExecutePreprocessor.timeout=-1 2>&1 | grep -v "%|"
step "done"
