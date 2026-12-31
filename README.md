# GTA San Andreas autopilot: training pipeline

An AI that drives in GTA San Andreas: it keeps its lane, stops at red lights, sets off on green and
leaves a gap to the traffic. This repository holds the final model (`hd_3`), everything needed to run it
in the game, and the code that trained it.

**How it works.** Three small camera networks read the traffic light, the lane and the next junction. With the
lidar, the car's own state and the road map they give 46 numbers, about 10 times a second. A recurrent network
(LSTM, 128 units) turns them into one of 10 pedal/steering actions. Fixed rules on top handle red lights, bends
and the gap to other cars.

**How it was trained.** By imitation, not by reward: a scripted teacher drives, the network copies it, then the
network drives while the teacher notes what it should have done at every step (DAgger). The last round
learned from 627,635 steps (2,068 drives, about 253 km, part in the game and part in a simulator).

## Results

Test in the game, 2026-12-23, with 12 cars around. The start points (one in five) are reserved: training never picks them.

| | Drives | Passed | Lights crossed (green / amber / red) |
|---|---|---|---|
| Traffic-light starts | 60 | 60 | 25 / 0 / 0 |
| Road starts | 40 | 38 | 13 / 0 / 0 |

Read the score with these limits:

- Reserved start points are not unknown streets. Training drives that began elsewhere passed within 10 m of 86 of the 100 test starts
  (and 28 have a training drive starting within 15 m, in either direction).
- The drives are short (median 61 m and 127 m). 14 of the 100 covered less than 30 m, mostly waiting at a red or in a queue.
- "Passed" means no crash, red light, leaving the road or getting stuck.
- The two failures were a start point on the wrong road level and a false collision signal. Both were fixed afterwards; the test was not run again.
- The simulator's sensor-error model (`sim_calibration.npz`) includes detector outputs from some held-out drives, and earlier versions were scored on the same held-out places.
- hd_1 to hd_3 were trained before a map-reading fault was fixed (one-way roads were read in reverse), so part of the recordings holds wrong-way driving there. Filter it before training again.
- The recordings behind hd_1 to hd_3 were made without traffic: `car_range`, `ped_range` and `car_damaged` always had the same value.
  The network learned nothing from them. Avoiding traffic is the work of the lidar rule (`lidar_gap.py`), and with cars around these
  inputs take values the network never saw in those stages.
- It pulls away badly on very steep hills.

## Contents

| Path | What it is |
|---|---|
| `demo_drive.ps1` | the demo: the model drives two fixed routes in the game |
| `models/dagger/hd_3_latest.zip` | the final driving model (`hd_1`, `hd_2`, `gr_11`: the steps before it) |
| `models/*_detector_*.pt` | the light, lane and junction networks; the `.json` beside each holds its test results |
| `models/sim_calibration.npz` | the detectors' recorded errors, replayed by the simulator |
| `src/gta_sa/schema.py` | the 46 inputs and 10 actions |
| `src/gta_sa/teacher_drive.py` | drives the car (teacher or model, game or simulator) and records it |
| `src/gta_sa/teacher.py` | the teacher's steering |
| `src/gta_sa/bc_pretrain.py` | trains the driving model on recordings |
| `src/gta_sa/sim_env.py` | the simulator |
| `src/gta_sa/map_light.py`, `signal_filter.py`, `lidar_gap.py` | the traffic-light and gap rules |
| `src/gta_sa/*_detector.py` | the three camera networks |
| `bridge/` | scripts that run inside the game (CLEO Redux) |
| `plugins/` | camera and frame-rate plugins (C++ source and built `.asi`) |
| `tools/train_policy.sh`, `tools/train_detectors.sh` | the training stages with the settings really used |

Not in git: the recordings (`data/`, 121 MB, in the team's zip) and the detectors' camera frames (about 10 GB).
Not included at all: the game and its files. You need your own copy of GTA San Andreas 1.0 US.

## Install

1. Python 3.11 or newer, in this folder:
   ```powershell
   py -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   ```
2. In the game folder, install [CLEO Redux](https://github.com/cleolibrary/CLEO-Redux) and an ASI loader. The detectors were trained
   with the *SA Proper Roads* textures (through Modloader); without them they read the road less well.
3. Copy into the game folder:

   | From | To |
   |---|---|
   | `bridge/gtasa_control.js` | `CLEO/gtasa_control[mem].js` |
   | `bridge/gtasa_perception.js` | `CLEO/gtasa_perception[mem].js` |
   | `bridge/streaming_memory.js` | `CLEO/streaming_memory[mem].js` (only with a large-address-aware `gta_sa.exe`) |
   | `plugins/camera/gtasa_camera.asi` | `scripts/gtasa_camera.asi` |
   | `plugins/performance/projai_perf.asi` | `scripts/projai_perf.asi` (optional: smoother frame rate) |

4. Create two text files in the game folder, the parts of the screen the camera networks look at:
   - `gtasa_camera_crop.txt` with `0.30 0.18 0.70 0.64`
   - `gtasa_camera_road_crop.txt` with `0.0 0.42 1.0 0.88`
5. Tell the scripts where the game is:
   ```powershell
   $env:GTA_DIR = "C:/Games/GTA San Andreas"
   ```

## Run the demo

Start the game, begin a new game and wait until the character stands in the alley. Then, in a PowerShell with
the same rights as the game (administrator if the game runs as administrator):

```powershell
.\demo_drive.ps1                 # two fixed routes, about 3 minutes
.\demo_drive.ps1 -Mode lights    # random starts at traffic lights, from the reserved test starts
.\demo_drive.ps1 -Mode roads     # random starts on roads, from the reserved test starts
```

Do not click another window while it drives: the game pauses.

## Try it without playing

The simulator needs only the game's road map (`data/Paths`), not a running game. In Git Bash:

```bash
export GTA_DIR="C:/Games/GTA San Andreas" PYTHONPATH=.
.venv/Scripts/python.exe -m src.gta_sa.teacher_drive --sim --log "$GTA_DIR/cleo_redux.log" \
  --driver policy --deterministic --model models/dagger/hd_3_latest.zip \
  --map-lights --brake-steer --lidar-gap --bend-speed --max-speed 10 \
  --light-spawns train --episodes 5 --max-steps 350 --no-save
```

## Train

Put the zip's `data/` folder here first. In Git Bash:

```bash
tools/train_policy.sh list 3      # which recordings stage 3 learns from
tools/train_policy.sh collect 3   # new simulator drives: the model drives, the teacher labels
tools/train_policy.sh train 3     # retrain stage 3, written as models/dagger/new_hd_3_*
```

| Stage | Starts from | Steps | Epochs | Learning rate | Best validation loss |
|---|---|---|---|---|---|
| hd_1 | gr_11 (camera only) | 535,409 | 6 | 5e-4 | 1.027 |
| hd_2 | hd_1 | 459,416 | 4 | 3e-4 | 0.947 |
| hd_3 | hd_2 | 627,635 | 5 | 3e-4 | 0.879 |

The three validation losses come from different data mixes, so they show the trend, not an exact comparison.

New recordings in the game:

```bash
# the teacher drives
tools/drive.sh teacher.log --driver teacher --light-spawns train --episodes 30 --max-steps 350 --out data/teacher.npz
# the model drives, the teacher labels every step (DAgger)
tools/drive.sh dagger.log --driver policy --model models/dagger/hd_3_latest.zip --map-lights --brake-steer \
  --light-detector models/light_detector_v7_bumper.pt --lane-detector models/lane_detector_b2_bumper.pt \
  --junction-detector models/junction_detector_v4.pt --road-spawns train --episodes 30 --max-steps 400 --out data/dagger.npz
```

The camera networks: `FRAMES=<folder> tools/train_detectors.sh light|lane|junction`. Record frames with
`--save-frames <dir>` (lights) and `--save-road-frames <dir>` (road) on teacher drives.
