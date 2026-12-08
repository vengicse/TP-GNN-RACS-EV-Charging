#!/bin/bash
# Full pipeline on a RunPod GPU pod. The pod stops itself when the script exits (success or failure).
cd /workspace/jeet
trap 'echo EXIT $(date); touch /workspace/jeet/DONE; sleep 900; runpodctl stop pod $RUNPOD_POD_ID' EXIT
export PIP_BREAK_SYSTEM_PACKAGES=1
pip install -q lightgbm scikit-learn holidays pandas scipy > logs/pip.log 2>&1
nvidia-smi --query-gpu=name,memory.total --format=csv > logs/gpu.txt
python -c "import torch;print(torch.__version__, torch.cuda.is_available())" >> logs/gpu.txt
date > logs/start.txt
# forecasting: both sites in parallel on the one GPU
python code/forecast.py --site caltech --seeds 0 1 2 > logs/fc_caltech.log 2>&1 &
python code/forecast.py --site jpl --seeds 0 1 2 > logs/fc_jpl.log 2>&1 &
wait
date > logs/fc_done.txt
python code/schedule.py --site caltech jpl --period val --jobs 8 > logs/sched_val.log 2>&1
python code/schedule.py --site caltech jpl --period test --jobs 8 > logs/sched_test.log 2>&1
date > logs/end.txt
tar czf /workspace/fetch.tgz logs results/*/metrics_*.json results/*/schedule_results*.json results/*/qstar.json \
  results/*/sched/P_*g0.6.npy results/*/aggfc_*_s0.npz
