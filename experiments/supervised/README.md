# Supervised training

Use Python 3.11+ for preparation with NumPy, PyArrow, Pillow, OpenCV and ONNX Runtime. Training and evaluation require PyTorch, torchvision, ONNX, NumPy, Pillow and pycocotools. Candidate replay also uses SciPy.

Check the rank assignments using only Python from this directory. Each command that calls `prepare.py` needs a new output directory outside the checkout.

```bash
python prepare.py --plans-only /path/to/rank-check
```

For a full run, set `VALOR_HOME` to the [completed pilot](../no-finetune/RUN.md) with its original and compressed ONNX exports, weights and prepared splits. Set `CACHE_ROOT` to its cache and `FTCACHE` to a separate writable cache. Use absolute paths. Supply authorized copies of the [inputs](config/inputs.json) under each cache's `downloads/` directory as listed there.

```bash
python prepare.py /path/to/run
cd /path/to/run
python code/train.py cuda res mob arc yolo
python code/evaluate.py cuda res mob arc yolo
python code/audit.py --strict
```

To test one update, run `python code/train.py cpu res --smoke` after preparation.

[Configuration](config/protocol.json) · [Instruction recount](code/recount.py) · [Candidate scoring](code/replay.py)
