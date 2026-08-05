# Execution-time results

This directory contains the summarized execution-time measurements reported in the numerical experiments.

The experiments were performed on:

- CPU: AMD Ryzen 9 5900HX with Radeon Graphics
- RAM: 32 GB
- Operating system: Microsoft Windows 11 Home Single Language, 64-bit (version 10.0.26200)
- Python: 3.13.6
- mpmath: 1.3.0

For each nonlinear system, methods M1, M2, and M3 were executed with the same initial approximation, arithmetic precision, stopping criterion, and structured linear solver.

The reported execution times are the medians of three independent runs. Only the iterative process was timed. The computation of reference solutions, generation of figures, and writing of output files were excluded.

The systems were evaluated in their full stated dimensions. The synchronized systems were not reduced to their associated scalar equations.

## Reproducing the benchmark

From the repository root, run:

```bash
python scripts/benchmark_execution_times.py --systems S1,S2,S3,S4,S5,S6 --repetitions 3
```

The summarized values used in the article are stored in:

```text
execution_time_summary.csv
```

Wall-clock times depend on hardware, software environment, and system load. Therefore, exact values may differ on another computer.
