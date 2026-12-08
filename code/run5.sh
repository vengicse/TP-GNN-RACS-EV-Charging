#!/bin/bash
# Orchestrator v6: TP-GNN with mean-coherence loss; ablations; scheduling; package; stop.
cd /workspace/jeet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
trap 'echo EXIT $(date) >> logs/run5.out; touch /workspace/jeet/DONE; sleep 900; runpodctl stop pod $RUNPOD_POD_ID' EXIT
mkdir -p logs/v1
for s in caltech jpl; do python code/forecast.py --site $s --seeds 0 1 2 --models TP-GNN > logs/fc2_${s}_tpgnn.log 2>&1; done
date > logs/fc2_done.txt
ABL=("TP-GNN w/o phys-graph" "TP-GNN w/o dyn-graph" "TP-GNN w/o hier-head" "TP-GNN w/o monotone" "TP-GNN w/o coherence")
( python code/forecast.py --site caltech --seeds 0 --models "${ABL[@]}" > logs/abl2_caltech.log 2>&1
  python code/forecast.py --site jpl --seeds 0 --models "${ABL[@]}" > logs/abl2_jpl.log 2>&1 ) &
python code/schedule.py --site caltech jpl --period val --jobs 7 > logs/sched2_val.log 2>&1
python code/schedule.py --site caltech jpl --period test --jobs 7 > logs/sched2_test.log 2>&1
wait
date > logs/end.txt
tar czf /workspace/fetch.tgz logs results_v1 results_v2 results/*/metrics_*.json results/*/schedule_results*.json results/*/qstar.json \
  results/*/sched/P_*.npy results/*/aggfc_{TP-GNN,GWNet-Q,LightGBM-Q,SNaive,STGCN-Q,PatchTST-Q}_s0.npz
