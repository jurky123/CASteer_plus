#!/usr/bin/env bash
# Run from CASteer. GPU_A/B/C can be set to three permitted physical GPU IDs.
set -euo pipefail
cd "$(dirname "$0")/../.."
source reproduction/acceptance/env.sh
gpu_a=${GPU_A:-4}
gpu_b=${GPU_B:-5}
gpu_c=${GPU_C:-6}
out=results/acceptance
mkdir -p "$out"
"$py" -u reproduction/acceptance/fetch_schnell.py --model schnell > "$out/schnell_download.log" 2>&1 &
fetch_a=$!
"$py" -u reproduction/acceptance/fetch_schnell.py --model sd35 > "$out/sd35_download.log" 2>&1 &
fetch_b=$!
CUDA_VISIBLE_DEVICES="$gpu_a" "$py" -u reproduction/acceptance/independent.py base adaptive map_adaptive > "$out/gpu4.log" 2>&1 &
sd_a=$!
CUDA_VISIBLE_DEVICES="$gpu_b" "$py" -u reproduction/acceptance/independent.py cal_adaptive rank1 beta110 > "$out/gpu5.log" 2>&1 &
sd_b=$!
(
    export CUDA_VISIBLE_DEVICES="$gpu_c"
    "$py" -u reproduction/acceptance/visual.py > "$out/visual.log" 2>&1
    "$py" -u reproduction/acceptance/timing.py > "$out/timing.log" 2>&1
    "$py" -u reproduction/acceptance/independent.py cal > "$out/independent_cal.log" 2>&1
    "$py" -u reproduction/acceptance/blank.py > "$out/blank.log" 2>&1
    "$py" -u reproduction/acceptance/checks.py > "$out/checks.log" 2>&1
    "$py" -u reproduction/acceptance/paper_raw.py > "$out/paper_raw.log" 2>&1
) &
sd_c=$!
wait "$fetch_a"; wait "$sd_a"
(
    export CUDA_VISIBLE_DEVICES="$gpu_a"
    "$py" -u reproduction/acceptance/mmdit.py schnell > "$out/mmdit_schnell.log" 2>&1
    "$py" reproduction/extensions/sd_first/score.py "$out/schnell"
    "$py" reproduction/extensions/sd_first/contrasts.py "$out/schnell"
) &
mm_a=$!
wait "$fetch_b"; wait "$sd_b"
(
    export CUDA_VISIBLE_DEVICES="$gpu_b"
    "$py" -u reproduction/acceptance/mmdit.py sd35 > "$out/mmdit_sd35.log" 2>&1
    "$py" reproduction/extensions/sd_first/score.py "$out/sd35"
    "$py" reproduction/extensions/sd_first/contrasts.py "$out/sd35"
) &
mm_b=$!
wait "$sd_c"
CUDA_VISIBLE_DEVICES="$gpu_c" "$py" -u reproduction/acceptance/score_independent.py > "$out/independent_eval.log" 2>&1
CUDA_VISIBLE_DEVICES="$gpu_c" "$py" -u reproduction/acceptance/sd_speed.py > "$out/sd_speed.log" 2>&1
wait "$mm_a"; wait "$mm_b"
"$py" reproduction/acceptance/report.py
