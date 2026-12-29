#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s bench -v
(cd offline-engine && python3 -m unittest -v test_v09 test_screen)
(cd research/boom && python3 -m unittest -v test_boom)
(cd research/spatial && python3 -m unittest -v test_spatial)
(cd tools/preflight && python3 test_recorder.py)
