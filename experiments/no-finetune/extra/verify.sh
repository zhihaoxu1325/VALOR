#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
root=$PWD
source ../env.sh
cd "$root"
for d in mobile face yolo;do
 (cd "$d";python src/vector.py)
 python audit.py "$d"
done
python combine.py
test "$(wc -l < all_models.csv)" -eq 141
