# Distributed Matrix Multiplication Using MPI in C

## Assignment objective
Implement matrix multiplication using the Message Passing Interface (MPI) in C by distributing rows of the first matrix across multiple processes, broadcasting the second matrix, computing partial results independently, and gathering the final matrix at the root process. Verify correctness against serial multiplication and evaluate execution time, speedup and parallel efficiency.

## Files
- `matrix_mpi.c`: complete MPI implementation.
- `Makefile`: compile, demo, tests and clean targets.
- `benchmark.sh`: repeated benchmark runs and CSV export (Bash).
- `README.md`: setup, algorithm and demonstration instructions.

## Requirements and installation
Install an MPI implementation (Open MPI or MPICH), a C compiler and optionally GNU Make. Choose one MPI implementation, not both.

Ubuntu / Debian / Windows Subsystem for Linux (Ubuntu):
```sh
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev
```
macOS with Homebrew:
```sh
brew install open-mpi
```

## Build and execute
Open a terminal in the project directory.
```sh
make
mpirun -np 2 ./matrix_mpi
mpirun -np 4 ./matrix_mpi 5 3 4
mpirun -np 4 ./matrix_mpi 512 512 512
```
Without Make:
```sh
mpicc -O2 -std=c11 -Wall -Wextra matrix_mpi.c -o matrix_mpi
mpirun -np 2 ./matrix_mpi 2 2 2
```
Arguments `M K N` represent A(M × K) and B(K × N). With no arguments, all dimensions are 4. Small matrices (all dimensions <= 8) are printed automatically. Input values are generated deterministically. Choose a process count that fits your available CPU slots. On Open MPI only, `--oversubscribe` allows a small correctness demonstration with more processes than slots, but avoid it for performance measurements.

## Algorithm
1. Initialize MPI and obtain each process rank and the total process count.
2. Rank 0 initializes matrices A and B and calculates row counts/displacements.
3. Broadcast matrix B using `MPI_Bcast`.
4. Distribute blocks of A using `MPI_Scatterv`.
5. Each rank multiplies its own rows of A by all of B.
6. Collect result blocks using `MPI_Gatherv` into C on rank 0.
7. Compare C element-by-element with the serial result and print performance metrics.
8. Free allocated memory and finalize MPI.

For P processes and M rows, each process receives floor(M/P) rows, with one additional row for each of the first M mod P ranks. Ranks with no rows still participate in every collective. Rectangular matrices are supported.

## Example (expected mathematical output)
```sh
mpirun -np 2 ./matrix_mpi 2 2 2
```
A and B both equal:
```
1 2
3 4
```
C must equal:
```
 7 10
15 22
```
Rank 0 and rank 1 each receive one row; verification should print PASS. Runtime values depend on the machine.

## Testing
```sh
make test
```
Tests cover a single process, uneven row counts, rectangular matrices, and more processes than rows. Every invocation compares parallel output with the serial reference and exits nonzero on mismatch or invalid arguments. A 4-process test requires at least 4 MPI slots unless oversubscription is enabled.

## Performance analysis
```sh
bash benchmark.sh 512 3
# Optional: choose different process counts
PROCESSES="1 2 4 8" bash benchmark.sh 1024 3
```
The script writes measured data to `benchmark.csv`. Run on a machine with enough available CPU cores/slots, and compare medians across trials. Parallel time is the maximum local elapsed time across all ranks for broadcasting B, scattering A, multiplication, and gathering C. It excludes setup, output, and verification. Serial time measures only the same multiplication kernel on rank 0. Thus the comparison includes MPI communication costs. Speedup = serial time / parallel time. Efficiency (%) = 100 × speedup / number of processes. Small matrices may be slower in parallel because of MPI overhead. Results depend on the machine, rank placement and network; no speedup is guaranteed.

## Complexity and limitations
- Serial arithmetic: O(MKN).
- Each rank's arithmetic: O(ceil(M/P)KN) at most, with communication overhead in addition.
- Every rank stores a complete copy of B; rank 0 stores the full A and C and a serial reference.
- This uses row-wise decomposition rather than a 2-D block algorithm; MPI counts and displacements are limited to INT_MAX elements per matrix, and available RAM may impose much smaller limits.
- Verification is exact for the generated integer inputs; accumulators are 64-bit or wider (`long long`).
- Multiple MPI ranks may run on one computer or multiple configured machines. Multi-host execution needs MPI-specific host configuration and shared or deployed binaries.

## Conclusion
The project demonstrates message passing, data decomposition, independent computation, collective communication and result verification in a distributed-memory programming model.
