# Test systems and default parameters

| System | Dimension | Initial point | Tolerance | Decimal precision |
|---|---:|---|---:|---:|
| S1 | 20 | `(0.64,...,0.64)^T` | `1e-1023` | 1400 |
| S2 | 50 | `(0.9,...,0.9)^T` | `1e-1023` | 1400 |
| S3 | 200 | `(0.1,...,0.1)^T` | `1e-1999` | 2200 |
| S4 | 500 | `(0.001,...,0.001)^T` | `1e-1023` | 1200 |
| S5 | 1079 | `(1,...,1)^T` | `1e-1024` | 1300 |
| S6 | 2024 | `(0.1,...,0.1)^T` | `1e-2000` | 2200 |
| S7 | 4 | `(0.22,-0.32,0.44,-0.52)^T` | `1e-100` | 500 |

S5 uses the odd dimension `n=1079` to avoid the singularity of the cyclic
Jacobian at the synchronized initial point when `n` is even.

The coefficient in S2 is `2e-5`, equivalently `2/10^5`.
