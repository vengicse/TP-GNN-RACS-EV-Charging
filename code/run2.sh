#!/bin/bash
# Orchestrator v2 (cost-reduced): main models 3 seeds; ablations 1 seed run in parallel with scheduling.
cd /workspace/jeet
trap 'echo EXIT $(date) >> logs/run2.out; touch /workspace/jeet/DONE; sleep 900; runpodctl stop pod $RUNPOD_POD_ID' EXIT
for s in caltech jpl; do
  until [ -f results/$s/metrics_TP-GNN_wo_CQR_s2.json ]; do sleep 30; done
done
pkill -9 -f "[f]orecast.py --site" ; sleep 3
date > logs/fc_done.txt
ABL=("TP-GNN w/o phys-graph" "TP-GNN w/o dyn-graph" "TP-GNN w/o hier-head" "TP-GNN w/o monotone" "TP-GNN w/o coherence")
python code/forecast.py --site caltech --seeds 0 --models "${ABL[@]}" > logs/abl_caltech.log 2>&1 &
python code/forecast.py --site jpl --seeds 0 --models "${ABL[@]}" > logs/abl_jpl.log 2>&1 &
python code/schedule.py --site caltech jpl --period val --jobs 6 > logs/sched_val.log 2>&1
python code/schedule.py --site caltech jpl --period test --jobs 6 > logs/sched_test.log 2>&1
wait
date > logs/end.txt
tar czf /workspace/fetch.tgz logs results/*/metrics_*.json results/*/schedule_results*.json results/*/qstar.json \
  results/*/sched/P_*.npy results/*/aggfc_{TP-GNN,GWNet-Q,LightGBM-Q,SNaive,STGCN-Q,PatchTST-Q}_s0.npz
