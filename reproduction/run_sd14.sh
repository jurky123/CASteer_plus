#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/reproduction/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
py="${PYTHON:-python}"
out=results/sd14
"$py" -m scripts.diffusion.estimate_steering_vectors --model_name sd14 --concept snoopy --mode concrete --num_prompts 50 --output_dir "$out/vectors"
for concept in snoopy mickey; do
    shared=(--model_name sd14 --generate_concept "$concept" --num_images_per_prompt 10 --batch_size 10 --seed 0 --template_path exp/datasets/eval/clip_templates.json)
    "$py" -m scripts.diffusion.run_with_steering "${shared[@]}" --output_dir "$out/$concept/orig"
    "$py" -m scripts.diffusion.run_with_steering "${shared[@]}" --output_dir "$out/$concept/casteer" --steering_strength 2 --intermediate_clipping --use_all_diffusion_steps erase --concept_path "$out/vectors/snoopy.pt"
    "$py" -m scripts.diffusion.produce_scores --dir "$out/$concept" --concept "$concept" --num_workers 2 --batch_size 32
done
