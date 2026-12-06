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

# the Quick, Draw! classifiers (345 things, then the classroom's 100),
# behind a run already holding ~/longrun-cls
$PY -u tools/long_run.py --root "$HOME/longrun-cls" --wait-lock \
    --only hub-cls-quickdraw hub-cls-quickdraw-100 >> "$LOGS/cls.out" 2>&1
# Quick, Draw! drawings several to a canvas: their detector (quickdraw-det) at
# 320 and 640, in a root of its own (it does not queue behind ~/longrun)
$PY -u tools/long_run.py --root "$HOME/longrun-qd" --wait-lock \
    --only 'hub-quickdraw-det-*' >> "$LOGS/qd-det.out" 2>&1
# the last ed-l: DocLayNet (behind any run already holding ~/longrun)
$PY -u tools/long_run.py --wait-lock --only hubl-doclaynet-640 >> "$LOGS/driver.log" 2>&1

echo "===== $(date '+%F %T') boot queue done" >> "$LOGS/boot-queue.log"
