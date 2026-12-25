#!/usr/bin/env bash
# The training a machine picks up again after a reboot, one run after another
# (cron: @reboot sleep 240 && bash ~/project/easydetect/tools/boot_queue.sh wait).
# Each long_run skips the steps it has finished, so a queue that is all done
# ends at once; edit it here and `git pull` on the machine.
#
#   bash tools/boot_queue.sh check      # what is left, the login and the disk; starts nothing
#   bash tools/boot_queue.sh wait       # begins once nobody has used the GPU for 20 minutes
#   bash tools/boot_queue.sh wait math  # and the systemd service math has ended (one or more)
#   touch ~/longrun/go                  # it is waiting: begin now
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOGS="$HOME/longrun"
STATE="$LOGS/state"
OI="$HOME/datasets/openimages"
COCO="$HOME/datasets/coco"

# ed-l at 640 px for the hub; the short ones
# first, then Open Images (three days or so) while its download runs beside them
STEPS="hubl-d-fire-640 hubl-pyro-sdis-640 hubl-caucafall-640 coco-data hubl-coco-text-640
       hubl-textocr-640 oi-data hubl-openimages-640 hubl-izembek-640"

# somebody else's work on the GPU: over 15% busy, or over 4 GB held (a desktop takes 1 or 2)
gpu_in_use() {
    local now
    now="$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" || return 0
    echo "$now" | awk -F', *' '$1 > 15 || $2 > 4000 {used = 1} END {exit !used}'
}

service_on() {
    local unit
    for unit in "$@"; do systemctl is-active --quiet "$unit" && return 0; done
    return 1
}

wait_for_gpu() {                            # and for the services named to end
    local free=0 need="${QUEUE_FREE_CHECKS:-20}"
    echo "$(date '+%F %T') waiting for the GPU to be free${*:+, and for $* to end}" >> "$LOGS/boot-queue.log"
    rm -f "$LOGS/go"
    while [ "$free" -lt "$need" ] && [ ! -e "$LOGS/go" ]; do
        if service_on "$@" || gpu_in_use; then free=0; else free=$((free + 1)); fi
        sleep "${QUEUE_CHECK_EVERY:-60}"
    done
    rm -f "$LOGS/go"
    echo "$(date '+%F %T') the GPU is free: beginning" >> "$LOGS/boot-queue.log"
}

# read whole before it runs: `git pull` below may change this very file
main() {
    if [ "$1" = check ]; then
        echo "left: $($PY tools/long_run.py --left --only $STEPS)"
        $PY -c "from huggingface_hub import whoami; print('Hugging Face:', whoami()['name'])" 2>&1 | tail -1
        if flock -n "$LOGS/.queue" true; then echo "queue: not started"; else
            echo "queue: on, last said: $(tail -1 "$LOGS/boot-queue.log")"
        fi
        df -h "$HOME" | awk 'NR == 2 {print "free disk: " $4}'
        exit
    fi

    mkdir -p "$STATE" "$OI"
    exec 9> "$LOGS/.queue"                  # one queue at a time, a waiting one too
    if ! flock -n 9; then echo "the queue is on already (see: bash tools/boot_queue.sh check)"; exit 1; fi
    if [ "$1" = wait ]; then wait_for_gpu "${@:2}"; fi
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
        flock -n "$OI/.lock" $PY -u tools/openimages2yolo.py --out "$OI" >> "$LOGS/oi-data.out" 2>&1 9>&- &
    fi

    # behind whatever holds ~/longrun/.lock (another training)
    $PY -u tools/long_run.py --wait-lock --stall 43200 --only $STEPS >> "$LOGS/hub-large.out" 2>&1
    # then the ed-l of every other dataset, most pictures first (another machine
    # may be coming the other way: tools/ed_l_all.sh)
    $PY -u tools/long_run.py --wait-lock --stall 43200 --all-ed-l big >> "$LOGS/ed-l.out" 2>&1

    echo "===== $(date '+%F %T') boot queue done" >> "$LOGS/boot-queue.log"
}

main "$@"; exit
