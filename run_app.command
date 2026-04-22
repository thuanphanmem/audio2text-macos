#!/bin/bash
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$DIR/.venv/bin/python3" ]; then
  "$DIR/.venv/bin/python3" "$DIR/app.py"
else
  /usr/bin/env python3 "$DIR/app.py"
fi
