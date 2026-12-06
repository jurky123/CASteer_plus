#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source reproduction/acceptance/env.sh
mkdir -p results/refine
CUDA_VISIBLE_DEVICES=4 "$py" -m reproduction.refine.fit
CUDA_VISIBLE_DEVICES=6 "$py" -m reproduction.refine.flux fit
CUDA_VISIBLE_DEVICES=4 "$py" -m reproduction.refine.localization
"$py" -m reproduction.refine.checks
for spec in '4 0' '5 1' '6 2'; do
    read -r gpu i <<< "$spec"
    (export CUDA_VISIBLE_DEVICES=$gpu
     "$py" -m reproduction.refine.trial pilot defaults --worker "$i" --workers 3
     "$py" -m reproduction.refine.trial confirm defaults --worker "$i" --workers 3) &
    tasks+=("$!")
done
CUDA_VISIBLE_DEVICES=5 "$py" -m reproduction.refine.metrics pilot defaults &
tasks+=("$!")
CUDA_VISIBLE_DEVICES=4 "$py" -m reproduction.refine.metrics confirm defaults &
tasks+=("$!")
CUDA_VISIBLE_DEVICES=6 "$py" -m reproduction.refine.semantic sd pilot intent intent_local intent_local_neutral intent_local@1.5 intent_local@2.5 &
tasks+=("$!")
"$py" -m reproduction.refine.finish &
tasks+=("$!")
"$py" -m reproduction.refine.semantic_finish &
tasks+=("$!")
CUDA_VISIBLE_DEVICES=5 "$py" -m reproduction.refine.anchor sd pilot guard anchor_light anchor &
tasks+=("$!")
"$py" -m reproduction.refine.anchor_finish &
tasks+=("$!")
CUDA_VISIBLE_DEVICES=4 "$py" -m reproduction.refine.tune_strength &
tasks+=("$!")
CUDA_VISIBLE_DEVICES=6 "$py" -m reproduction.refine.anchor sd pilot fusion_anchor_light fusion_anchor fusion_anchor_strong &
tasks+=("$!")
"$py" -m reproduction.refine.repair_finish &
tasks+=("$!")
for task in "${tasks[@]}"; do wait "$task"; done
"$py" -m reproduction.refine.matched
CUDA_VISIBLE_DEVICES=4 "$py" -m reproduction.refine.all_fid sd
CUDA_VISIBLE_DEVICES=6 "$py" -m reproduction.refine.all_fid flux
"$py" -m reproduction.refine.fresh_original
"$py" -m reproduction.refine.report
"$py" -m reproduction.refine.gallery
"$py" -m reproduction.refine.blind sd
"$py" -m reproduction.refine.blind flux
"${XLSX_PYTHON:-$py}" -m reproduction.refine.export
