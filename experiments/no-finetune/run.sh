#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
set -u
if [ "$#" -eq 0 ]; then
 echo 'Use bash run.sh verify for reaggregation, or bash run.sh resume for missing stages.'
 exit 0
fi
if [ "$1" = resume ]; then
 test -f "$CACHE_ROOT/downloads/val.parquet" && test -f models/resnet50.pth || exit 3
 if [ ! -f results/original.logits.npy ]; then python -u src/base.py | tee logs/base.log; fi
 if [ ! -f "$CACHE_ROOT/fc.npz" ] || [ ! -f results/shapes.json ]; then python -u src/spectrum.py | tee logs/svd.log; fi
 if [ ! -f results/fisher.npz ]; then python -u src/fisher.py | tee logs/fisher.log; fi
 if [ ! -f results/LCNN-C.logits.npy ]; then python -u src/baselines.py | tee logs/baselines.log; fi
 python -u src/check.py | tee logs/check.log
 python -u src/sp.py | tee logs/sp.log
 python -u src/trace.py | tee logs/traces.log
 python -u src/search.py bsr | tee -a logs/beam.log
 python -u src/search.py valor | tee -a logs/valor.log
 python -u src/count.py | tee logs/count.log
elif [ "$1" != verify ]; then exit 2; fi
python src/vector.py | tee logs/vector.log
python src/summary.py | tee logs/summary.log
python src/report.py
