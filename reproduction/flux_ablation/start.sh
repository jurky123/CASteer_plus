#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
source reproduction/acceptance/env.sh
mkdir -p results/flux_ablation
exec "$py" -u -m reproduction.flux_ablation.queue >> results/flux_ablation/dispatch.log 2>&1
