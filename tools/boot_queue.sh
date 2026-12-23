#!/usr/bin/env bash
# The training a machine picks up again after a reboot, one run after another
# (cron: @reboot sleep 240 && bash ~/project/easydetect/tools/boot_queue.sh).
# Each long_run skips the steps it has finished, so a queue that is all done
# ends at once; edit it here and `git pull` on the machine.
#
#   bash tools/boot_queue.sh check      # what is left, the login and the disk; starts nothing
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOGS="$HOME/longrun"
STATE="$LOGS/state"
OI="$HOME/datasets/openimages"
COCO="$HOME/datasets/coco"

# ed-l at 640 px for the hub, published where it beats the ed-s there; the short ones
# first, then Open Images (three days or so) while its download runs beside them
STEPS="hubl-d-fire-640 hubl-pyro-sdis-640 hubl-caucafall-640 coco-data hubl-coco-text-640
       hubl-textocr-640 oi-data hubl-openimages-640 hubl-izembek-640"

# read whole before it runs: `git pull` below may change this very file
main() {
    if [ "$1" = check ]; then
        echo "left: $($PY tools/long_run.py --left --only $STEPS)"
        $PY -c "from huggingface_hub import whoami; print('Hugging Face:', whoami()['name'])" 2>&1 | tail -1
        df -h "$HOME" | awk 'NR == 2 {print "free disk: " $4}'
        exit
    fi

    mkdir -p "$STATE" "$OI"
    echo "===== $(date '+%F %T') boot queue" >> "$LOGS/boot-queue.log"
    git pull -q >> "$LOGS/boot-queue.log" 2>&1

    # kept for the days this runs: a login that is changed meanwhile does not stop it
    HF_TOKEN="$($PY -c 'from huggingface_hub import get_token; print(get_token() or "")')"
    if [ -n "$HF_TOKEN" ]; then
        export HF_TOKEN
    else
        unset HF_TOKEN
        echo "not logged in to Hugging Face: nothing will be published" >> "$LOGS/boot-queue.log"
    fi

    # marked as done, but taken off the disk since
    [ -f "$OI/data.yaml" ] && [ -d "$OI/images/train" ] || rm -f "$STATE/oi-data.done"
    [ -d "$COCO/images/train2017" ] && [ -d "$COCO/images/val2017" ] || rm -f "$STATE/coco-data.done"

    # Open Images comes down beside the training; its step waits for the lock
    if [ ! -f "$STATE/oi-data.done" ]; then
        flock -n "$OI/.lock" $PY -u tools/openimages2yolo.py --out "$OI" >> "$LOGS/oi-data.out" 2>&1 &
    fi

    # behind whatever holds ~/longrun/.lock (another training)
    $PY -u tools/long_run.py --wait-lock --stall 43200 --only $STEPS >> "$LOGS/hub-large.out" 2>&1

    echo "===== $(date '+%F %T') boot queue done" >> "$LOGS/boot-queue.log"
}

main "$@"; exit
