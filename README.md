# CE-403 Term Project — Wavefronts at Scale

**Student:** Cagri Akdag (1006284)  
**Personal ID:** 4 / seed 4017 / match +2 / mismatch -4 / gap -3.

This implementation uses only C/C++, OpenMP, MPI and CUDA. The same parameterized recurrence is used throughout. ID 0 is reserved for the instructor's published tests.

## Build, test and measure

Linux / WSL with GCC, OpenMP, MPI, GNU Make, Python 3 and GNU time:
```sh
make cpu mpi
bash run_all.sh cpu --test-only
bash run_all.sh mpi --test-only
bash run_cpu_mpi.sh
```
CUDA requires NVIDIA's toolkit (`nvcc`) and a supported GPU. Nsight Systems (`nsys`) or Nsight Compute (`ncu`) is required for measured profiling evidence.
```sh
export PATH=/usr/local/cuda-13.1/bin:$PATH  # adjust for the installed toolkit
make cuda
bash run_all.sh cuda --test-only
bash run_all.sh cuda
```
For all three phases in one run: `bash run_all.sh all`. Then run `bash run_extension.sh` for the affinity-controlled hybrid tuning comparison. Default size 20000 x 20000, default 5 repetitions. Optional flags: `--N 12000 --M 16000 --max-cores 8`. For MPI launch flags use `MPI_FLAGS` (e.g. `MPI_FLAGS=--oversubscribe` only if necessary). The benchmark rejects any incorrect result and preserves every measured run. The raw output and RSS logs are in `logs/raw`; session CSVs and hardware snapshots are under `logs`.

The submitted report already contains the measured WSL results. To regenerate it from the committed CSVs:
```sh
python3 report.py
```
The report generator needs ReportLab (install via python3-reportlab or pip install reportlab inside a virtual environment). The report is written to report/CE403_1006284_Cagri_Akdag_Report.pdf. Nsight Systems captured host CUDA API measurements; Nsight Compute could not access host GPU performance counters (ERR_NVGPUCTRPERM). The original profile and error outputs are in logs/.

## Commands for individual versions

```sh
bin/sequential 1000 1000 4
bin/omp_diagonal 1000 1000 4 4
bin/omp_tiled 1000 1000 4 4 64
mpirun -np 4 bin/mpi_pipeline 1000 1000 4 64
mpirun -np 2 bin/mpi_pipeline 1000 1000 4 64 2 32
mpirun -np 2 bin/pingpong 1048576 32
bin/cuda_sw 1000 1000 4 naive 32
bin/cuda_sw 1000 1000 4 tiled 32
bin/cuda_sw 1000 1000 4 optimized 32
```

All alignment programs print exactly one result line. `mpi_pipeline` runs pure MPI with four arguments after the program name, or the MPI+OpenMP extension with two additional arguments. Sequence generation and startup are excluded from elapsed time. Large inputs use linear DP border/diagonal storage, never a full matrix; thread-private tile buffers are bounded by the selected tile size.

## Project organization

- `common.h`: exact sequence generator, personal scoring, deterministic tie break, unsigned checksum.
- `sequential.c`: two-row baseline.
- `omp_diagonal.c`: three anti-diagonals with an OpenMP barrier per diagonal.
- `tile.h`, `omp_tiled.c`: tile wavefront, in-place borders and two row buffers per worker.
- `mpi_pipeline.c`: column decomposition, block-row pipeline, collective checksum and deterministic global best.
- `pingpong.c`: latency / bandwidth microbenchmark.
- `cuda_sw.cu`: naive launch-per-diagonal, shared-memory tiled and rolling-diagonal optimized variants; GPU reduction.
- `benchmark.py`: correctness verification and reproducible five-run measurements.
- `report.py`: evidence-driven report and plots.
- `DEFENSE.md`: explanation and live change exercises.
- `logs/`: measured raw evidence; no fabricated results.

The archive includes the local Git repository and actual measurement records. The instructor also requires sharing the repository and a live defense; the local repository has not been published to a remote. STATUS.md records the evidence and remaining external submission requirements.
