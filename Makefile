CC = mpicc
CFLAGS = -O2 -std=c11 -Wall -Wextra -Wpedantic
TARGET = matrix_mpi

.PHONY: all demo test clean
all: $(TARGET)

$(TARGET): matrix_mpi.c
	$(CC) $(CFLAGS) $< -o $@

demo: $(TARGET)
	mpirun -np 2 ./$(TARGET) 4 4 4

test: $(TARGET)
	mpirun -np 1 ./$(TARGET) 2 2 2
	mpirun -np 2 ./$(TARGET) 5 3 4
	mpirun -np 4 ./$(TARGET) 2 3 2

clean:
	rm -f $(TARGET) benchmark.csv
