# Source from the CASteer directory.
export PYTHONPATH="$PWD:$PWD/reproduction/deps"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
py="${PYTHON:-python}"
