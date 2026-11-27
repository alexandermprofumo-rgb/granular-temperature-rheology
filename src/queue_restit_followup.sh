#!/bin/bash
# Runs the restitution follow-up ahead of the rest of the 3D size scan, which
# was paused (SIGSTOP) on 11-27 at 11:20 so the battery could charge. Waits for
# mains power and a half-charged battery, runs the follow-up, then resumes the
# frozen 3D jobs where they stopped. Progress: queue_restit_followup.log.
cd "$(dirname "$0")"
until pmset -g batt | grep -q "AC Power" && \
      [ "$(pmset -g batt | grep -o '[0-9]*%' | tr -d %)" -ge 50 ]; do sleep 60; done
echo "starting restitution follow-up at $(date '+%m-%d %H:%M')"
caffeinate -i ./run_restit_followup.sh 12
echo "follow-up done at $(date '+%m-%d %H:%M'); resuming 3D size scan"
pkill -CONT -f 'run_size3d.sh'
pkill -CONT -f 'lmp_serial -in ../in.granular_3d_ss'
echo "3D resumed at $(date '+%m-%d %H:%M')"
