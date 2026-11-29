#!/bin/bash
# Before work: stop the night's ed-l training (and a publish under way), so
# the GPU is free; the next evening goes on from the last epoch saved.
pkill -f "long_run.py --only hubl-"
sleep 2
pkill -f -- "--internal hub .* 640 l$"
pkill -f "tools/hub_publish.py"
exit 0
