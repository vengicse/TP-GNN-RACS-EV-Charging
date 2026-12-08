#!/bin/bash
# Orchestrator v4: rerun test scheduling (filename fix), wait for ablations, package, stop.
cd /workspace/jeet
trap 'echo EXIT $(date) >> logs/run4.out; touch /workspace/jeet/DONE; sleep 900; runpodctl stop pod $RUNPOD_POD_ID' EXIT
python code/schedule.py --site caltech jpl --period test --jobs 6 > logs/sched_test.log 2>&1
while pgrep -f "forecast.py --site" >/dev/null; do sleep 30; done
date > logs/end.txt
tar czf /workspace/fetch.tgz logs results/*/metrics_*.json results/*/schedule_results*.json results/*/qstar.json \
  results/*/sched/P_*.npy results/*/aggfc_{TP-GNN,GWNet-Q,LightGBM-Q,SNaive,STGCN-Q,PatchTST-Q}_s0.npz
