#!/usr/bin/env bash
# The ed-l (640 px) of every easydetect-hub dataset that has none: downloaded,
# trained and published whatever it scores, until none is left.
#
#   bash tools/ed_l_all.sh          # sets the machine up if need be, then begins (in the background)
#   bash tools/ed_l_all.sh check    # what is left, what each GPU is on, what failed
#   bash tools/ed_l_all.sh stop     # stops here; the same command as above carries on
#
# With several GPUs each takes the next dataset nobody has, fewest pictures first.
# With one it goes from the most pictures, behind whatever holds ~/longrun/.lock, so
# two machines meet in the middle. After a power cut it begins again by itself (cron).
cd "$(dirname "$0")/.." || exit 1
HERE="$PWD"
PY=.venv/bin/python
LOGS="$HOME/longrun"
PIDS="$LOGS/ed-l.pids"
TOKEN="$LOGS/ed-l.token"
GPUS="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"
[ "$GPUS" -ge 1 ] || { echo "no NVIDIA GPU here (nvidia-smi lists none)"; exit 1; }
if [ "$GPUS" -gt 1 ]; then ORDER=small; else ORDER=big; fi

# this job's own token, if it was given one, before the machine's login
if [ -s "$TOKEN" ]; then HF_TOKEN="$(cat "$TOKEN")"; export HF_TOKEN; fi

# may the token write to the hub? (no answer from the network is no "no")
may_write() {
    $PY - <<'EOF'
import sys

sys.path.insert(0, "tools")
from hub_publish import REPO
from huggingface_hub import HfApi

api = HfApi()
try:
    try:
        api.auth_check(REPO, write=True)
    except TypeError:                           # an older huggingface_hub
        sys.exit(api.whoami()["name"] != REPO.split("/")[0])
except Exception as exc:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    sys.exit(status in (401, 403, 404) or "Token" in type(exc).__name__)
EOF
}

setup() {
    for tool in wget unzip git; do
        command -v $tool > /dev/null || { echo "first: sudo apt install -y wget unzip git python3-venv"; exit 1; }
    done
    if ! $PY -c "import torch, nncf, onnx, pyarrow, huggingface_hub, easydetect" 2> /dev/null; then
        echo "setting up .venv (some GB, once)"
        python3 -m venv .venv || { echo "first: sudo apt install -y python3-venv"; exit 1; }
        $PY -m pip install -q --upgrade pip
        $PY -m pip install -q -e ".[train]" pyarrow huggingface_hub pillow || exit 1
    fi
    $PY -c "import sys, torch; sys.exit(not torch.cuda.is_available())" ||
        { echo "PyTorch does not see the GPU (its driver may be too old for this PyTorch)"; exit 1; }
    may_write && return
    if [ ! -t 0 ]; then                         # cron: train on, publishing is tried again later
        echo "the Hugging Face token here may not write to the hub"
        return
    fi
    echo "the Hugging Face login here may not write to the hub. A token that may, for this"
    echo "job only (kept in $TOKEN; the login of this machine stays as it is):"
    read -rsp "token (not shown): " HF_TOKEN; echo
    export HF_TOKEN
    may_write || { echo "that token may not write to the hub either; nothing begun"; exit 1; }
    mkdir -p "$LOGS"
    (umask 077; printf '%s' "$HF_TOKEN" > "$TOKEN")
}

begin() {
    mkdir -p "$LOGS"
    free="$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)"
    [ "$free" -ge 300 ] || echo "note: ${free} GB free here; the datasets may want some 300 GB"
    exec 8> "$LOGS/.ed-l"                       # one of these at a time
    flock -n 8 || { echo "it is on already: bash tools/ed_l_all.sh check"; exit 1; }
    HF_TOKEN="$($PY -c 'from huggingface_hub import get_token; print(get_token() or "")')"
    export HF_TOKEN
    : > "$PIDS"
    for ((g = 0; g < GPUS; g++)); do
        # a stall is 12 hours: a big download can be that quiet
        if [ "$GPUS" -gt 1 ]; then ONE="--worker $g"; else ONE="--wait-lock"; fi
        CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID setsid nohup $PY -u tools/long_run.py \
            $ONE --stall 43200 --all-ed-l $ORDER >> "$LOGS/ed-l-$g.out" 2>&1 < /dev/null &
        echo $! >> "$PIDS"
        sleep "${ED_L_APART:-20}"               # the first one begins the downloads
    done
}

case "${1:-start}" in
start)
    setup
    if [ "$GPUS" -gt 1 ] && ! crontab -l 2> /dev/null | grep -q ed_l_all; then
        (crontab -l 2> /dev/null; echo "@reboot sleep 240 && bash $HERE/tools/ed_l_all.sh start") | crontab - || true
    fi
    begin
    echo "begun on $GPUS GPU(s); this window can be closed"
    bash "$0" check ;;
check)
    echo "datasets left (of 211): $($PY tools/long_run.py --left --all-ed-l big)"
    for ((g = 0; g < GPUS; g++)); do
        [ -f "$LOGS/ed-l-$g.out" ] && echo "GPU $g: $(grep -E ' \(try |waiting for|failed|still downloading' "$LOGS/ed-l-$g.out" | tail -1)"
    done
    failed="$(ls "$LOGS/state" 2> /dev/null | grep '^hubl-.*\.failed$' | sed 's/\.failed//' | tr '\n' ' ')"
    [ -n "$failed" ] && echo "failed: $failed"
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
    df -h "$HOME" | awk 'NR == 2 {print "free disk: " $4}' ;;
stop)
    crontab -l 2> /dev/null | grep -v ed_l_all | crontab - 2> /dev/null
    [ -f "$PIDS" ] || { echo "nothing was begun here"; exit 0; }
    while read -r pid; do
        pkill -TERM -s "$pid" 2> /dev/null       # its own session: the runner
    done < "$PIDS"
    pkill -TERM -f "tools/long_run.py .*--internal hub .* 640 l$" 2> /dev/null
    echo "stopped; bash tools/ed_l_all.sh carries on" ;;
*)  sed -n 2,12p "$0" ;;
esac
