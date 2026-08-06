# Supplementary code for the sixth-order method M1

This repository contains the Python implementations and numerical material
associated with the comparison of methods M1, M2, and M3 on systems S1--S7.

## Supplementary mathematical note

A detailed discussion of classical optimization benchmarks and network
models included in the Hadamard-factorizable class is available in:

[Known subfamilies included in the Hadamard-factorizable class](docs/known_subfamilies_in_hadamard_class.pdf)

The note provides detailed proofs and examples for:

- the Rastrigin gradient system;
- the Griewank gradient system;
- coupled-cell networks with synchronization subspaces;
- the SIS epidemic model on regular networks.

## Scope

The files `scripts/s1_m1_m2_m3.py` through `scripts/s6_m1_m2_m3.py` are
English versions of the original experiment programs. Their numerical logic
is preserved. In particular:

- every experiment is executed in its stated dimension `n`;
- all `n` components of the nonlinear function are evaluated;
- there is no reduction to a scalar synchronized equation;
- the Jacobian solvers are the same structure-aware solvers used in the
  original programs:
  - Sherman--Morrison formulas for S1--S4;
  - cyclic upper-bidiagonal solvers for S5--S6;
- S7 uses a dense LU factorization because it is a four-dimensional coupled
  system without the preceding matrix structures.

The scripts do not contain the synchronized-value shortcut that appeared in
an earlier draft of the supplementary repository.

## Requirements

- Python 3.9 or later
- `mpmath`
- `matplotlib` for the logarithmic plots

Install the dependencies with

```bash
python -m pip install -r requirements.txt
```

## Individual experiments

```bash
python scripts/s1_m1_m2_m3.py
python scripts/s2_m1_m2_m3.py
python scripts/s3_m1_m2_m3.py
python scripts/s4_m1_m2_m3.py
python scripts/s5_m1_m2_m3.py
python scripts/s6_m1_m2_m3.py
python scripts/s7_m1_m2_m3.py
```

Each script provides command-line options for dimension, initial point,
precision, tolerance, and maximum iterations when those parameters apply.
Use `--help` to display the available options.

## Execution-time benchmarks

Run all reference configurations once with

```bash
python scripts/benchmark_execution_times.py --repetitions 1
```

For a more stable timing estimate, use several repetitions:

```bash
python scripts/benchmark_execution_times.py --repetitions 5
```

The output is written to

```text
results/timings/execution_time_summary.csv
```

The benchmark imports the standalone S1--S7 programs directly. It does not
replace their solvers or reduce synchronized vectors to scalar variables.
The default S5 and S6 runs use high precision and large dimensions and can be
computationally expensive.

Wall-clock times are hardware- and software-dependent. For comparison within
one system, all three methods must be run on the same machine, with the same
precision, tolerance, initial point, and system-specific solver.

## Logarithmic error plots

Generate the S1 and S7 plots with

```bash
python scripts/generate_log_error_plots.py
```

The script writes

```text
figures/log_error_S1.pdf
figures/log_error_S1.png
figures/log_error_S7.pdf
figures/log_error_S7.png
results/log_plots/log_error_S1.csv
results/log_plots/log_error_S7.csv
```

The plotted quantity is

```text
log10(||x_k - x_*||_2)
```

against the iteration number. The high-precision reference roots are used
only to measure errors; they are not supplied to the iterative methods.

## Methods

The implementations reproduce the formulas described in `docs/METHODS.md`.
The systems and default numerical parameters are summarized in
`docs/SYSTEMS.md`.

## Citation

Citation metadata are provided in `CITATION.cff`. The Zenodo DOI can be added
after the public archival release.
