#!/bin/sh
set -eu
cd "$(dirname "$0")"
uv venv --allow-existing --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python solution.py
.venv/bin/python ensemble.py deeplab
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python ensemble.py mask2former
.venv/bin/python ensemble.py table
.venv/bin/python ensemble.py blend
.venv/bin/python validate_submission.py
