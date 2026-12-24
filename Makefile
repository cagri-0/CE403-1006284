CC = gcc
MPICC = mpicc
NVCC = nvcc
CFLAGS = -O3 -std=c11 -Wall -Wextra -fopenmp
CUDAFLAGS = -O3 -std=c++14
BIN = bin

.PHONY: all cpu mpi cuda clean
all: cpu mpi cuda
cpu: $(BIN)/sequential $(BIN)/omp_diagonal $(BIN)/omp_tiled
mpi: $(BIN)/mpi_pipeline $(BIN)/pingpong
cuda: $(BIN)/cuda_sw

$(BIN):
	mkdir -p $(BIN)

$(BIN)/sequential: sequential.c common.h | $(BIN)
	$(CC) $(CFLAGS) $< -o $@
$(BIN)/omp_diagonal: omp_diagonal.c common.h | $(BIN)
	$(CC) $(CFLAGS) $< -o $@
$(BIN)/omp_tiled: omp_tiled.c tile.h common.h | $(BIN)
	$(CC) $(CFLAGS) $< -o $@
$(BIN)/mpi_pipeline: mpi_pipeline.c tile.h common.h | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@
$(BIN)/pingpong: pingpong.c common.h | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@
$(BIN)/cuda_sw: cuda_sw.cu common.h | $(BIN)
	$(NVCC) $(CUDAFLAGS) $< -o $@
clean:
	rm -rf $(BIN)

