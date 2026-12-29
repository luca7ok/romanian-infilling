#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 RAYON_NUM_THREADS=2
PYTHON=${PYTHON:-.venv/bin/python}
ONE_DIRECTION="--max_delete 48 --no_delete_prob 0.5 --merge_prob 0.85 --random_merge --static_prob 1.0 --one_direction"

train() {
    name=$1
    shift
    if [ -f "checkpoints/$name/checkpoint-final/training.json" ]; then
        echo "skip $name: already trained"
        return
    fi
    if [ -n "${DRY_RUN:-}" ]; then
        echo "$PYTHON -m src.train_sft --output_dir checkpoints/$name --batch_size 8 $*"
        return
    fi
    mkdir -p "checkpoints/$name"
    echo "$(date +%H:%M) start $name"
    if "$PYTHON" -m src.train_sft --output_dir "checkpoints/$name" --batch_size 8 "$@" \
        > "checkpoints/$name/train.log" 2>&1; then
        echo "$(date +%H:%M) done $name"
    else
        echo "$(date +%H:%M) FAILED $name, see checkpoints/$name/train.log"
    fi
}

train sft_rowiki --dataset rowiki --epochs 1
train sft_roc --dataset roc --epochs 3
train sft_laroseda --dataset laroseda --epochs 3

train dreamon_rowiki_d16 --dreamon --time_weight linear --dataset rowiki --epochs 1 --max_delete 16 --no_delete_prob 0.5
train dreamon_roc_1d_e3 --dreamon --time_weight linear --dataset roc --epochs 3 --eval_steps 0.05 $ONE_DIRECTION
train dreamon_laroseda_1d --dreamon --time_weight linear --dataset laroseda --epochs 3 $ONE_DIRECTION
