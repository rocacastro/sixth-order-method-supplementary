# Reproducibility notes

## Full-dimensional execution

The S1--S6 programs operate on vectors of their stated dimensions. They do
not replace a synchronized vector by one scalar variable. This is important
for execution-time comparisons.

The programs retain the structure-aware linear solvers of the original
numerical implementation. These solvers exploit the Jacobian matrix form but
not a reduction of the nonlinear system dimension.

## Timing protocol

For timing comparisons:

1. use the same machine and Python environment for M1, M2, and M3;
2. use the same precision, tolerance, initial point, and maximum iterations;
3. avoid other heavy processes during execution;
4. repeat each run several times and report a median or mean;
5. state the processor, RAM, operating system, Python version, and `mpmath`
   version in the article or archived metadata.

The high-precision default runs of S5 and S6 can take several minutes or
longer, depending on the computer.

## Timing command

```bash
python scripts/benchmark_execution_times.py --repetitions 5
```

To run only selected systems:

```bash
python scripts/benchmark_execution_times.py --systems S1,S2,S7 --repetitions 5
```

## Plot command

```bash
python scripts/generate_log_error_plots.py
```
