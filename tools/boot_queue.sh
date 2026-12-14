#!/usr/bin/env bash
# The training a machine picks up again after a reboot, one run after another
# (cron: @reboot sleep 240 && bash ~/project/easydetect/tools/boot_queue.sh).
# Each long_run skips the steps it has finished, so a queue that is all done
# ends at once; edit it here and `git pull` on the machine.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOGS="$HOME/longrun"
mkdir -p "$LOGS"
echo "===== $(date '+%F %T') boot queue" >> "$LOGS/boot-queue.log"
git pull -q >> "$LOGS/boot-queue.log" 2>&1

# Quick, Draw! drawings several to a canvas, all 345 things (quickdraw-det) at
# 320 and 640; behind whatever holds ~/longrun/.lock (another training)
$PY -u tools/long_run.py --wait-lock \
    --only hub-quickdraw-det-data hub-quickdraw-det-320 hub-quickdraw-det-640 \
    >> "$LOGS/qd-det.out" 2>&1

echo "===== $(date '+%F %T') boot queue done" >> "$LOGS/boot-queue.log"
