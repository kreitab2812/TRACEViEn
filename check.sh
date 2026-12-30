#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for script in experiments/en_vi/*.sh; do bash -n "$script"; done
python3 -B -m vienthenic.assets --verify
python3 -B -m unittest discover -s tests -p test_vienthenic.py
