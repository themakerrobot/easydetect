#!/bin/bash
# ed-l for easydetect hub, after work: cron starts it in the evening and
# hub_night_stop.sh ends it before the morning; each night carries on from
# where the last stopped (a training from its last.pt). Smallest datasets
# first, each published as it finishes.
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/python -u tools/long_run.py --only 'hubl-*' --wait-lock \
    >> "$HOME/longrun/hub-l.out" 2>&1
