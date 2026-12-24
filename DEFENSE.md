# Defense notes — CE403

## Main ideas
1. **Smith–Waterman:** each cell takes the maximum of zero, diagonal plus match/mismatch, up plus gap, and left plus gap. Zero permits a local alignment to restart.
2. **Personal ID 4:** seed 4017; match 2; mismatch -4; gap -3. The ID selects the scoring table through k mod 8.
3. **Sequential:** current and previous rows contain all dependencies, so DP memory is O(M).
4. **OpenMP diagonal:** for d=i+j, dependencies are on d-1 and d-2. One barrier per diagonal is necessary. Bounds: max(1,d-M) through min(N,d-1). Each worker accumulates its own best/checksum; one critical merge per worker.
5. **OpenMP tiled:** independent tiles share a tile diagonal. Each tile reads top and left borders and the saved corner, uses two row buffers, writes bottom/right borders. It reduces synchronization events. Tile sizes trade cache locality and task count.
6. **MPI:** ranks own consecutive columns (including remainder). Block rows move right through the pipeline. Each message contains h+1 values, including the top-left corner of the next rank's block. Checksum uses MPI_Reduce. Global best uses MAX then minimum 64-bit row-major index among ranks with that maximum.
7. **MPI model:** one-way ping-pong T(n)=alpha+beta*n. Approximate regular-block stage time a+c*B, with a=alpha+4*beta, c=(M/P)*tc+4*beta; total (N/B+P-1)*(a+c*B). Differentiate and obtain B*=sqrt(N*a/((P-1)*c)). Uneven blocks, MPI protocol changes, cache effects and overlap cause disagreement.
8. **CUDA:** naive needs N+M-1 launches. Tiled needs ceil(N/T)+ceil(M/T)-1 launches, with local anti-diagonals and __syncthreads. Optimized shares five linear arrays instead of a quadratic shared tile. Only borders are stored globally. Block reductions add checksum atomically and compare score/i/j while protecting the global best.
9. **Extension D2:** use fewer MPI ranks and OpenMP tiled computation inside each local block, holding total workers fixed. Communication startup and synchronization change; performance improvement must be measured, not assumed.

## Measured results to explain

- Personal ID 4, 20000 x 20000: best 34 at (7494,12007), checksum 484676046.
- Sequential median: 0.478575511 s. Best OpenMP tiled: 0.176309909 s (eight threads, tile 64). MPI eight ranks: 0.177479938 s in strong scaling.
- Ping-pong fit: alpha 0.2066 us, beta 0.0870 ns/B (weighted least squares, w=1/T^2). Predicted B*=15.19 rows; measured best tested B=64 for four ranks.
- Best CUDA optimized: 0.038778881 s, 10.315 GCUPS, tile 64, 625 kernel launches on the 20000 x 20000 matrix.
- Corrected, affinity-controlled comparison: MPI 8 ranks 0.207931699 s; hybrid 1 rank x 8 threads, tile 128, block 20000: 0.177961103 s. This is 1.168x speedup or 14.4% lower time.
- CUDA profiling: Nsight Systems measured host API calls. Nsight Compute could not access performance counters. Do not claim measured GPU occupancy, bandwidth utilization or a kernel-level bottleneck.
- The first hybrid experiment did not reliably bind workers because MPI detection failed. The script now detects MPI with a compiler-wrapper fallback and binds each rank to its requested physical cores.

## Live-change practice
- Force ties by changing the scoring table temporarily; explain why only the earliest row-major position survives.
- Run rectangular input 23 x 31 with tile 7 and block height 17; explain both partial tile and remainder-column handling.
- Change tile size 16 to 64; predict smaller launch/barrier count but coarser parallelism and different shared memory usage.
- Change MPI block height 64 to 1024; predict lower message count but longer pipeline fill/drain.
- Explain why a full 100000 x 100000 matrix requires about 40 GB and why borders avoid it.

Keep the implementation and measured report open during preparation so you can answer questions using your own logs. The instructor will ask for a live modification.
