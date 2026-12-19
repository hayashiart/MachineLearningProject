#!/bin/zsh
# One experiment end to end: train -> field eval (plain + TTA) -> WiSE-FT
# (+ field eval) -> lab test (local appendix only).
#
#   ./run_experiment.sh <run_name> <train.py args...>
#   ./run_experiment.sh lab_synth_28 --recipe synth --freeze-epochs 3 --finetune-epochs 25
#
# PY defaults to the conda env `cifar10` (torch 2.15.0 / torchvision 0.29.2,
# identical to the .venv the baseline was trained with). caffeinate keeps the
# MacBook awake; train.py raises its own QoS (see COMPARISON.md gotcha #1).
set -e
set -o pipefail
PY=${PY:-/opt/anaconda3/envs/cifar10/bin/python}
cd "${0:A:h}"
RUN=$1; shift
DIR=../runs/$RUN
mkdir -p $DIR

echo "[$(date '+%H:%M:%S')] $RUN: train $*"
caffeinate -is $PY train.py --run-name $RUN "$@" 2>&1 \
  | grep --line-buffered -v '^  ' > $DIR/train.log

# Log 3 (PlantDoc train/ in training): FIELD_SUBSET=test, NO_WISE=1
SUB=(--subset ${FIELD_SUBSET:-all})
echo "[$(date '+%H:%M:%S')] $RUN: field eval ${SUB[*]}"
$PY evaluate_field.py --checkpoint $DIR/best.pt $SUB > $DIR/eval_field.log 2>&1
$PY evaluate_field.py --checkpoint $DIR/best.pt $SUB --tta --tag tta > $DIR/eval_field_tta.log 2>&1

if [[ -z $NO_WISE && -f $DIR/lp.pt && "$*" != *--full-lab* ]]; then
  echo "[$(date '+%H:%M:%S')] $RUN: WiSE-FT"
  $PY wise_ft.py --run $DIR --field-curve > $DIR/wise_ft.log 2>&1
  $PY evaluate_field.py --checkpoint $DIR/wise.pt --tag wise > $DIR/eval_field_wise.log 2>&1
  $PY evaluate_field.py --checkpoint $DIR/wise.pt --tta --tag wise_tta > $DIR/eval_field_wise_tta.log 2>&1
fi

if [[ "$*" != *--full-lab* ]]; then
  echo "[$(date '+%H:%M:%S')] $RUN: lab test (local appendix)"
  $PY evaluate.py --checkpoint $DIR/best.pt > $DIR/eval_lab.log 2>&1
fi
echo "[$(date '+%H:%M:%S')] $RUN: done"
