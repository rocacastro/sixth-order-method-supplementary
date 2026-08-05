# Validation

The repository was checked with the following commands:

```bash
python -m py_compile scripts/*.py
python scripts/s1_m1_m2_m3.py --n 4 --tol 1e-30 --dps 80 --max_iter 10
python scripts/s2_m1_m2_m3.py --n 5 --tol 1e-30 --dps 80 --max_iter 10
python scripts/s3_m1_m2_m3.py --n 5 --tol 1e-30 --dps 80 --max_iter 10
python scripts/s4_m1_m2_m3.py --n 5 --tol 1e-30 --dps 80 --max_iter 10
python scripts/s5_m1_m2_m3.py --n 5 --tol 1e-30 --dps 80 --maxit 20
python scripts/s6_m1_m2_m3.py --n 5 --tol 1e-30 --dps 80 --maxit 20
python scripts/s7_m1_m2_m3.py --tol 1e-30 --dps 100 --max-iterations 10
python scripts/generate_log_error_plots.py
```

The tests use reduced dimensions and precision only to check code execution.
Reference timing results must be generated with the default configurations on
the computer used for the final numerical benchmark.
