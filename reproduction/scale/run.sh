#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source reproduction/acceptance/env.sh
mkdir -p results/scale
for spec in "sd ${GPU_A:-0}" "flux ${GPU_B:-1}"; do
    read -r model gpu <<< "$spec"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$py" -m reproduction.scale.fit "$model"
        "$py" -um reproduction.scale.generate "$model"
    ) > "results/scale/${model}_run.log" 2>&1 &
    jobs_scale+=("$!")
done
CUDA_VISIBLE_DEVICES="${GPU_C:-2}" "$py" -um reproduction.scale.generate sd --offset 1280 > results/scale/sd6.log 2>&1 &
jobs_scale+=("$!")
for pid in "${jobs_scale[@]}"; do wait "$pid"; done
CUDA_VISIBLE_DEVICES="${GPU_C:-2}" "$py" -um reproduction.scale.score sd &
p=$!
CUDA_VISIBLE_DEVICES="${GPU_B:-1}" "$py" -um reproduction.scale.score flux
wait "$p"
"$py" -m reproduction.scale.report
