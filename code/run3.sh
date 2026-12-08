#!/bin/bash
# Orchestrator v3: GPU jobs sequential (fixes CUDA OOM when two TP-GNN runs shared the GPU).
cd /workspace/jeet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
trap 'echo EXIT $(date) >> logs/run3.out; touch /workspace/jeet/DONE; sleep 900; runpodctl stop pod $RUNPOD_POD_ID' EXIT
while pgrep -f "forecast.py --site jpl" >/dev/null; do sleep 30; done
[ -f results/caltech/metrics_TP-GNN_wo_CQR_s2.json ] || python code/forecast.py --site caltech --seeds 0 1 2 --models TP-GNN > logs/fc_caltech_tpgnn.log 2>&1
[ -f results/jpl/metrics_TP-GNN_wo_CQR_s2.json ] || python code/forecast.py --site jpl --seeds 0 1 2 --models TP-GNN > logs/fc_jpl_tpgnn.log 2>&1
date > logs/fc_done.txt
ABL=("TP-GNN w/o phys-graph" "TP-GNN w/o dyn-graph" "TP-GNN w/o hier-head" "TP-GNN w/o monotone" "TP-GNN w/o coherence")
( python code/forecast.py --site caltech --seeds 0 --models "${ABL[@]}" > logs/abl_caltech.log 2>&1
  python code/forecast.py --site jpl --seeds 0 --models "${ABL[@]}" > logs/abl_jpl.log 2>&1 ) &
python code/schedule.py --site caltech jpl --period val --jobs 6 > logs/sched_val.log 2>&1
python code/schedule.py --site caltech jpl --period test --jobs 6 > logs/sched_test.log 2>&1
wait
date > logs/end.txt
tar czf /workspace/fetch.tgz logs results/*/metrics_*.json results/*/schedule_results*.json results/*/qstar.json \
  results/*/sched/P_*.npy results/*/aggfc_{TP-GNN,GWNet-Q,LightGBM-Q,SNaive,STGCN-Q,PatchTST-Q}_s0.npz
