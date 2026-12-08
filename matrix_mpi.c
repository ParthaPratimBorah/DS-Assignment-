/* Distributed Matrix Multiplication Using MPI in C
 * Row-wise decomposition, uneven row counts, and serial verification.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>
#include <errno.h>

static void *allocate(size_t count, size_t size) {
    if (count == 0) count = 1; /* Valid buffer for zero-row ranks. */
    void *p = count <= SIZE_MAX / size ? malloc(count * size) : NULL;
    if (!p) {
        fprintf(stderr, "Memory allocation failed.\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        exit(EXIT_FAILURE);
    }
    return p;
}

static int positive_int(const char *s, int *out) {
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v <= 0 || v > INT_MAX) return 0;
    *out = (int)v;
    return 1;
}

/* A: rows x k, B: k x n, C: rows x n. */
static void multiply(const int *a, const int *b, long long *c,
                     int rows, int k, int n) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < n; ++j) {
            long long sum = 0;
            for (int t = 0; t < k; ++t)
                sum += (long long)a[(size_t)i * k + t] * b[(size_t)t * n + j];
            c[(size_t)i * n + j] = sum;
        }
    }
}

static void print_int_matrix(const char *name, const int *a, int r, int c) {
    printf("\n%s (%d x %d):\n", name, r, c);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < c; ++j) printf("%6d", a[(size_t)i * c + j]);
        putchar('\n');
    }
}

static void print_result(const long long *a, int r, int c) {
    printf("\nMatrix C (%d x %d):\n", r, c);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < c; ++j) printf("%8lld", a[(size_t)i * c + j]);
        putchar('\n');
    }
}

int main(int argc, char **argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Only rank 0 parses input; everyone receives the same configuration. */
    int dims[3] = {4, 4, 4}; /* M, K, N */
    int valid = 1;
    if (rank == 0) {
        if (argc != 1 && argc != 4) valid = 0;
        if (argc == 4)
            for (int i = 0; i < 3; ++i)
                if (!positive_int(argv[i + 1], &dims[i])) valid = 0;
        /* Classic MPI collectives use int counts and displacements. */
        if (valid && ((long long)dims[0] * dims[1] > INT_MAX ||
                      (long long)dims[1] * dims[2] > INT_MAX ||
                      (long long)dims[0] * dims[2] > INT_MAX)) valid = 0;
        if (!valid)
            fprintf(stderr, "Usage: %s [M K N]\nUse positive dimensions; each matrix must contain at most INT_MAX elements.\n", argv[0]);
    }
    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!valid) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);
    int m = dims[0], k = dims[1], n = dims[2];

    /* Give one extra row to each of the first (m %% size) ranks. */
    int base = m / size, extra = m % size;
    int local_rows = base + (rank < extra);
    int *a_counts = NULL, *a_displs = NULL;
    int *c_counts = NULL, *c_displs = NULL;
    int *a = NULL;
    long long *c = NULL;
    int *b = allocate((size_t)k * n, sizeof(*b));
    int *local_a = allocate((size_t)local_rows * k, sizeof(*local_a));
    long long *local_c = allocate((size_t)local_rows * n, sizeof(*local_c));

    if (rank == 0) {
        a = allocate((size_t)m * k, sizeof(*a));
        c = allocate((size_t)m * n, sizeof(*c));
        a_counts = allocate(size, sizeof(*a_counts));
        a_displs = allocate(size, sizeof(*a_displs));
        c_counts = allocate(size, sizeof(*c_counts));
        c_displs = allocate(size, sizeof(*c_displs));
        int offset = 0;
        for (int p = 0; p < size; ++p) {
            int rows = base + (p < extra);
            a_counts[p] = rows * k;
            a_displs[p] = offset * k;
            c_counts[p] = rows * n;
            c_displs[p] = offset * n;
            offset += rows;
        }
        /* Reproducible input values (1 through 9 and 1 through 7). */
        for (size_t i = 0; i < (size_t)m * k; ++i) a[i] = (int)(i % 9) + 1;
        for (size_t i = 0; i < (size_t)k * n; ++i) b[i] = (int)(i % 7) + 1;
    }

    /* Parallel phase: distribution, computation and collection. */
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    MPI_Bcast(b, k * n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(a, a_counts, a_displs, MPI_INT,
                 local_a, local_rows * k, MPI_INT, 0, MPI_COMM_WORLD);
    multiply(local_a, b, local_c, local_rows, k, n);
    MPI_Gatherv(local_c, local_rows * n, MPI_LONG_LONG_INT,
                c, c_counts, c_displs, MPI_LONG_LONG_INT, 0, MPI_COMM_WORLD);
    double elapsed = MPI_Wtime() - start, parallel_time = 0.0;
    MPI_Reduce(&elapsed, &parallel_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int correct = 1;
    if (rank == 0) {
        long long *reference = allocate((size_t)m * n, sizeof(*reference));
        double serial_start = MPI_Wtime();
        multiply(a, b, reference, m, k, n);
        double serial_time = MPI_Wtime() - serial_start;
        for (size_t i = 0; i < (size_t)m * n; ++i) {
            if (reference[i] != c[i]) {
                fprintf(stderr, "Mismatch at result element %zu.\n", i);
                correct = 0;
                break;
            }
        }
        printf("\nDistributed Matrix Multiplication Using MPI\n");
        printf("A: %d x %d | B: %d x %d | C: %d x %d\n", m, k, k, n, m, n);
        printf("MPI processes: %d\n", size);
        if (size <= 32) {
            printf("Row distribution:\n");
            for (int p = 0; p < size; ++p)
                printf("  Rank %d: %d row(s)\n", p, a_counts[p] / k);
        }
        if (m <= 8 && k <= 8 && n <= 8) {
            print_int_matrix("Matrix A", a, m, k);
            print_int_matrix("Matrix B", b, k, n);
            print_result(c, m, n);
        }
        printf("\nVerification: %s\n", correct ? "PASS" : "FAIL");
        printf("Serial time:   %.9f seconds\n", serial_time);
        printf("Parallel time: %.9f seconds\n", parallel_time);
        if (parallel_time > 0 && serial_time > 0) {
            double speedup = serial_time / parallel_time;
            printf("Speedup:       %.4f x\n", speedup);
            printf("Efficiency:    %.2f %%\n", 100.0 * speedup / size);
        } else {
            printf("Speedup:       N/A (timer resolution)\nEfficiency:    N/A\n");
        }
        free(reference);
    }
    /* Ensure every process returns the same success/failure status. */
    MPI_Bcast(&correct, 1, MPI_INT, 0, MPI_COMM_WORLD);
    free(a); free(b); free(c); free(local_a); free(local_c);
    free(a_counts); free(a_displs); free(c_counts); free(c_displs);
    MPI_Finalize();
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
