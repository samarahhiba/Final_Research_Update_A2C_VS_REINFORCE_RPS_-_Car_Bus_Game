#!/usr/bin/env bash
# Run every experiment in this project, then build outputs/RESULTS.md.
#   bash run_all.sh           # main runs + multi-seed + crash-cost sweep
#   QUICK=1 bash run_all.sh   # fast smoke test (few episodes, 2 seeds, separate folder)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

if [[ "${QUICK:-0}" == "1" ]]; then
  O=outputs/_quick
  $PY scripts/run_rps.py --episodes 60 --fp --outdir $O/rps
  $PY scripts/run_car_bus.py --episodes 40 --outdir $O/car_bus
  $PY scripts/run_final_multiseed.py --experiment all --seeds 0 1 \
      --rps_episodes 60 --car_bus_episodes 40 --car_bus_eval_episodes 20 --outdir $O/final_multiseed
  echo "Quick run OK -> $O"
  exit 0
fi

echo "=== 1/5  RPS: REINFORCE vs A2C (+ FP averaging) ==="
$PY scripts/run_rps.py --episodes 600 --fp

echo "=== 2/5  Car-Bus: REINFORCE vs A2C ==="
$PY scripts/run_car_bus.py --episodes 600

echo "=== 3/5  Multi-seed diagnostics + crash-cost sweep (slowest step) ==="
$PY scripts/run_final_multiseed.py --experiment all --crash_sweep

echo "=== 4/5  Weight dumps ==="
$PY scripts/inspect_weights.py
$PY scripts/inspect_rps_weights.py

echo "=== 5/5  Report ==="
$PY scripts/make_report.py
echo "Done. Open outputs/RESULTS.md"
