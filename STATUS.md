# Evidence status

- Student: Cagri Akdag (1006284), personal ID 4, seed 4017, scores +2/-4/-3.
- All eight alignment variants compiled and passed 96 distinct variant/test combinations on WSL Ubuntu. Published, personal-ID, edge and rectangular cases were verified; every benchmark run was checked.
- CPU, MPI, CUDA and extension measurement phases completed on the student's computer on 24 December 2026. CSVs, raw outputs, RSS files and hardware snapshots are preserved in logs/.
- The corrected extension session (20261224_132050_649723) uses core binding and compares eight MPI ranks with hybrid configurations using eight total workers.
- Nsight Systems captured the host CUDA API trace. Nsight Compute failed with ERR_NVGPUCTRPERM. No unmeasured GPU occupancy, bandwidth or instruction-level counters are reported.
- The report is generated directly from the actual logs and is 11 pages including the AI usage appendix.
- The local Git history contains genuine commits from the preparation session, not backdated checkpoints. Publishing/sharing the repository with the instructor and completing the live defense remain external submission requirements.
