#!/bin/bash
# Starts the 3D size scan once the gap-closing runs have finished, on mains
# power, with the machine kept awake. Progress: queue_size3d.log.
cd "$(dirname "$0")"
until grep -q "GAPS_OVERNIGHT_COMPLETE" queue_gaps_overnight.log 2>/dev/null; do sleep 120; done
until pmset -g batt | grep -q "AC Power"; do sleep 60; done
echo "starting 3D size scan at $(date '+%m-%d %H:%M')"
caffeinate -i ./run_size3d.sh 12
echo "done at $(date '+%m-%d %H:%M')"
