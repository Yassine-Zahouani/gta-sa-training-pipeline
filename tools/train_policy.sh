#!/bin/bash
# The three training stages behind the final driving model, with the settings that were really used
# (2026-12-22): gr_11 -> hd_1 -> hd_2 -> hd_3. Compare with models/dagger/hd_*_bc_report.json.
#
#   tools/train_policy.sh list 3      show the recordings a stage learns from (trains nothing)
#   tools/train_policy.sh collect 2   simulator drives for stage 2 or 3: the model drives, the teacher labels
#   tools/train_policy.sh train 3     train a stage; writes models/dagger/new_hd_<n>_* (the originals stay)
#
# Needs data/ (it comes with the team's zip, not with git) and the game's road map: GTA_DIR/data/Paths.
cd "$(dirname "$0")/.."
export GTA_DIR="${GTA_DIR:-D:/games/GTA San Andreas}" PYTHONPATH=. PYTHONUNBUFFERED=1
PY="${PY:-.venv/Scripts/python.exe} -W ignore"
D=models/dagger; k=$2

case "$k" in
  1) INIT=$D/gr_11_latest.zip                    # camera-only model: its map inputs start at weight 0
     DATA=("data/v16/*.npz" "data/v17/*.npz" "data/sim/gr15_lights.npz" "data/sim/gr15_roads.npz")
     ARGS=(--epochs 6 --lr 5e-4 --light-weight 6 --zero-map-inputs --file-weight "data/sim/*=0.5") ;;
  2) INIT=$D/hd_1_latest.zip; N=150
     DATA=("data/v16/*.npz" "data/v17/*.npz" "data/sim/hd2_*.npz")
     ARGS=(--epochs 4 --lr 3e-4 --light-weight 6 --file-weight "data/sim/*=1.0") ;;
  3) INIT=$D/hd_2_latest.zip; N=200
     DATA=("data/v16/*.npz" "data/v17/*.npz" "data/v19/hd2_*.npz" "data/sim/hd2_*.npz" "data/sim/hd3_*.npz")
     ARGS=(--epochs 5 --lr 3e-4 --light-weight 3 --file-weight "data/v19/*=2") ;;
  *) sed -n 2,10p "$0"; exit 1 ;;
esac

case "$1" in
  list) for p in "${DATA[@]}"; do ls $p; done ;;
  collect)
    [ -z "$N" ] && { echo "stage 1 uses recordings only"; exit 1; }
    mkdir -p data/new_sim
    SIM=(--log "$GTA_DIR/cleo_redux.log" --sim --map-lights --driver policy --model "$INIT" --episodes $N --max-steps 350)
    OMP_NUM_THREADS=1 $PY -m src.gta_sa.teacher_drive "${SIM[@]}" --light-spawns train --seed $((3000 + 10 * k)) \
      --out data/new_sim/hd${k}_lights.npz &
    OMP_NUM_THREADS=1 $PY -m src.gta_sa.teacher_drive "${SIM[@]}" --road-spawns train --seed $((3001 + 10 * k)) \
      --out data/new_sim/hd${k}_roads.npz &
    wait ;;
  train)
    $PY -m src.gta_sa.bc_pretrain --hd-map "$GTA_DIR/data/Paths" --data "${DATA[@]}" --init $INIT \
      --output $D/new_hd_$k --augment 0 --seq-len 64 --mask-unseen-red --hold-unseen-green --mistake-weight 3 "${ARGS[@]}" ;;
  *) sed -n 2,10p "$0"; exit 1 ;;
esac
