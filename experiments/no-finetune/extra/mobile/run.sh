set -e
python -u src/base.py >logs/base.log 2>&1
python -u src/spectrum.py >logs/spectrum.log 2>&1
python -u src/fisher.py >logs/fisher.log 2>&1
python -u src/count.py >logs/count.log 2>&1 &
pid=$!
python -u src/baselines.py >logs/base_methods.log 2>&1
python -u src/search.py bsr >logs/beam.log 2>&1
python -u src/search.py valor >logs/valor.log 2>&1
wait $pid
python -u src/vector.py >logs/vector.log 2>&1
