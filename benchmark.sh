#!/usr/bin/env bash
# Run with bash benchmark.sh [matrix_size] [repetitions]
# Override process counts: PROCESSES="1 2 4" bash benchmark.sh 512 3
set -euo pipefail
n=${1:-512}
reps=${2:-3}
[[ $n =~ ^[1-9][0-9]*$ && $reps =~ ^[1-9][0-9]*$ ]] || { echo 'Use positive integers.' >&2; exit 1; }
cd "$(dirname "$0")"
make
printf 'matrix_size,processes,trial,serial_seconds,parallel_seconds,speedup,efficiency_percent\n' > benchmark.csv
for p in ${PROCESSES:-1 2 4}; do
  for ((trial=1; trial<=reps; trial++)); do
    output=$(mpirun -np "$p" ./matrix_mpi "$n" "$n" "$n")
    printf '%s\n' "$output"
    grep -q 'Verification: PASS' <<< "$output"
    serial=$(awk '/^Serial time:/ {print $3}' <<< "$output")
    parallel=$(awk '/^Parallel time:/ {print $3}' <<< "$output")
    speedup=$(awk '/^Speedup:/ {print $2}' <<< "$output")
    efficiency=$(awk '/^Efficiency:/ {print $2}' <<< "$output")
    printf '%s,%s,%s,%s,%s,%s,%s\n' "$n" "$p" "$trial" "$serial" "$parallel" "$speedup" "$efficiency" >> benchmark.csv
  done
done
printf '\nResults saved to benchmark.csv\n'
