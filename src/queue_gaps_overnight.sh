#!/bin/bash
# Waits for mains power (runs stall on battery), then runs the gap-closing
# runs with the machine kept awake. Restartable. Progress: queue_gaps_overnight.log.
cd "$(dirname "$0")"
until pmset -g batt | grep -q "AC Power"; do sleep 60; done
echo "on AC at $(date '+%m-%d %H:%M'); starting gap-closing runs"
caffeinate -i ./run_gaps_overnight.sh 12
echo "done at $(date '+%m-%d %H:%M')"
