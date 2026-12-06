#!/usr/bin/env bash
# ========================================================
# Script Tambah Profil Google AI Studio untuk Linux Ubuntu
# ========================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -x "$SCRIPT_DIR/venv/bin/python3" ]; then
    PYTHON_CMD="$SCRIPT_DIR/venv/bin/python3"
elif [ -x "$SCRIPT_DIR/../.venv/bin/python3" ]; then
    PYTHON_CMD="$SCRIPT_DIR/../.venv/bin/python3"
else
    PYTHON_CMD="python3"
fi

$PYTHON_CMD "$SCRIPT_DIR/aistudio_cli.py" --add-account