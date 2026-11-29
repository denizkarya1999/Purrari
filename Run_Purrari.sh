#!/usr/bin/env bash
# Start Purrari. Uses the project's virtual environment when there is one.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if ! command -v python3 >/dev/null; then
  echo "Purrari needs Python 3.10 or later." >&2
  exit 1
fi
python=python3
[ -x .venv/bin/python ] && python=.venv/bin/python

if ! "$python" -c 'import tkinter' 2>/dev/null; then
  echo "Tkinter is missing. On Ubuntu or Debian: sudo apt install python3-tk" >&2
  exit 1
fi
if ! "$python" -c 'import ultralytics, cv2, PIL, matplotlib, yaml' 2>/dev/null; then
  echo "Some packages are missing. Install them with: $python -m pip install -r requirements.txt" >&2
  exit 1
fi
exec "$python" main.py "$@"
