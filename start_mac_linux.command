#!/bin/sh
# Double-click (macOS) or run: report on the CSV files in the folder "recordings" (or the synthetic example if
# it is empty). Files or folders can be given as arguments. The first start needs internet to install packages.
# Turn relative arguments into full paths before changing folder.
n=$#
while [ "$n" -gt 0 ]; do
  a=$1; shift; n=$((n - 1))
  if [ -e "$a" ]; then a="$(cd "$(dirname "$a")" && pwd)/$(basename "$a")"; fi
  set -- "$@" "$a"
done
cd "$(dirname "$0")" || exit 1
if [ ! -e .venv/ready ]; then
  if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then
    echo "Python 3.9 or newer was not found. Install it from https://www.python.org/downloads/ and start again."
    exit 1
  fi
  echo "First start: installing, this takes a minute or two..."
  python3 -m venv .venv && .venv/bin/python -m pip install -q --disable-pip-version-check numpy pandas matplotlib || exit 1
  touch .venv/ready
fi
exec .venv/bin/python src/insole_report.py start $INSOLE_ARGS "$@"
