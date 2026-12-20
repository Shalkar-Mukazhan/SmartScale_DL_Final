#!/bin/bash
# Double-click launcher: PREVIEW mode (no trained models needed). Uses the project's .venv.
cd "$(dirname "$0")" || exit 1
PY=".venv/bin/python"
if [ ! -x "$PY" ]; then echo "Cannot find .venv/bin/python in $(pwd). Create the environment first (see README)."; read -r -p "Press Enter to close"; exit 1; fi
"$PY" -m demo.app --preview
status=$?
if [ $status -ne 0 ]; then echo "SmartScale AI exited with an error (code $status)."; read -r -p "Press Enter to close"; fi
