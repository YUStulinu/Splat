#!/usr/bin/env bash
# The runs behind the README's numbers, one after another on an otherwise idle GPU.
set -e
cd "$(dirname "$0")/.."
SPLAT=build/Release/splat.exe
PY=.venv/Scripts/python

for scene in truck train; do
  rm -rf output/$scene
  $SPLAT train data/tandt/$scene --eval --out output/$scene > output/$scene.log 2>&1
done

# The synthetic museum capture: video -> COLMAP -> training -> viewer.
rm -rf data/museum_capture output/museum
$PY scripts/reconstruct.py data/museum_video.mp4 --name museum --work data/museum_capture --frames 150 --eval > output/museum_pipeline.log 2>&1
$PY scripts/check_poses.py data/museum_capture/sparse/0 --frames 180 --center 0,1.25,0 --radius 1.45 > output/museum_poses.txt

# Anvil against the native trainer, 7k iterations of Truck.
rm -rf output/truck_anvil
../Anvil/.venv/Scripts/python python/train_anvil.py data/tandt/truck --iters 7000 --eval --out output/truck_anvil > output/truck_anvil.log 2>&1
echo all done
