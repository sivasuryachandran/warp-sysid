#!/usr/bin/env bash
# Follow-up experiments W1-W4, in order. Each logs to logs/gaps_run/NN_<name>.log; a failed or skipped item is
# recorded and the script moves on. Predictions were committed first: results/gap_predictions.md.
#
#   experiments/run_gaps.sh                 # W1, W2, W4 on the CPU; W3 needs a CUDA GPU (skipped without one)
#   experiments/run_gaps.sh w3              # only the named items, e.g. W3 on the GPU VM
#
# W2 reads W1's stop iteration (results/contact_convergence.json), so run W1 first.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
LOG=logs/gaps_run
mkdir -p "$LOG"
SUMMARY=$LOG/summary.txt

ALL=(w1 w2 w3 w4)
ITEMS=("$@")
[[ ${#ITEMS[@]} -eq 0 ]] && ITEMS=("${ALL[@]}")

run_item() {
  case $1 in
    w1) SYSID_DEVICE=cpu $PY experiments/contact_convergence.py ;;
    w2) SYSID_DEVICE=cpu $PY experiments/headline_seeds.py ;;
    w3) $PY experiments/cpu_vs_gpu.py ;;   # chooses cpu / cuda itself, one process per device
    w4) SYSID_DEVICE=cpu $PY experiments/controller_seeds.py ;;
    *) echo "unknown item $1"; return 2 ;;
  esac
}

for item in "${ITEMS[@]}"; do
  idx=0; for i in "${!ALL[@]}"; do [[ ${ALL[$i]} == "$item" ]] && idx=$((i + 1)); done
  log=$(printf "%s/%02d_%s.log" "$LOG" "$idx" "$item")
  echo "=== $item -> $log"
  start=$(date +%s)
  run_item "$item" > "$log" 2>&1
  rc=$?
  case $rc in 0) st=PASS ;; 3) st=SKIP ;; *) st="FAIL(rc=$rc)" ;; esac
  printf "%-4s %-12s %6ds  %s\n" "$item" "$st" "$(( $(date +%s) - start ))" "$log" | tee -a "$SUMMARY"
  tail -n 2 "$log" | sed 's/^/    /'
done
echo "--- summary ($SUMMARY)"; cat "$SUMMARY"
if [[ -f $LOG/SKIPPED.md ]]; then echo "--- skipped"; cat "$LOG/SKIPPED.md"; fi  # no file: exit 0, not 1
