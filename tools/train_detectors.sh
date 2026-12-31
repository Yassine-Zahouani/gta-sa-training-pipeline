#!/bin/bash
# The three camera networks, with the settings that were really used. No game needed.
# usage: FRAMES=<folder with the camera frames> tools/train_detectors.sh light | lane | junction
# FRAMES holds light_frames_v4 (0.8 GB), road_frames_v3 (1.3 GB) and road_frames_v3_policy (8 GB): not in git nor in the
# team's zip. To record new ones: teacher_drive --save-frames / --save-road-frames (see README).
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTHONUNBUFFERED=1
PY="${PY:-.venv/Scripts/python.exe} -W ignore"; F="${FRAMES:?set FRAMES to the folder with the camera frames}"
case "$1" in
  light)    $PY -m src.gta_sa.light_detector train --frames "$F/light_frames_v4" --model models/new_light_detector.pt \
              --model-type cnn --split location --epochs 12 ;;
  lane)     $PY -m src.gta_sa.lane_detector train --frames "$F/road_frames_v3@2" "$F/road_frames_v3_policy@2" \
              --model models/new_lane_detector.pt --epochs 20 --min-brightness 50 --balance 1.0 ;;
  junction) # labels first (distance to the next junction, from the road map), then the network, started from the lane one
            $PY tools/label_junction_distance.py "$F/road_frames_v3"; $PY tools/label_junction_distance.py "$F/road_frames_v3_policy"
            $PY -m src.gta_sa.junction_detector train --frames "$F/road_frames_v3@2" "$F/road_frames_v3_policy@2" \
              --model models/new_junction_detector.pt --epochs 15 --init-lane models/lane_detector_b2_bumper.pt ;;
  *) sed -n 2,6p "$0"; exit 1 ;;
esac
