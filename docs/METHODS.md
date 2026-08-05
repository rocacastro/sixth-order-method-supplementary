# Iterative methods

Let `J_k = F'(x_k)`.

## M1

```text
y_k     = x_k - J_k^{-1} F(x_k)
w_k     = (F(x_k) + 2 F(y_k)) / F(x_k)        componentwise
z_k     = y_k - w_k ⊙ J_k^{-1} F(y_k)
x_{k+1} = z_k - w_k ⊙ J_k^{-1} F(z_k)
```

The same Jacobian factorization is reused in the three linear solves.

## M2

```text
y_k     = x_k - J_k^{-1} F(x_k)
z_k     = y_k - 5 J_k^{-1} F(y_k)
x_{k+1} = y_k - (1/5) J_k^{-1} [9 F(y_k) + F(z_k)]
```

## M3

```text
y_k     = x_k - J_k^{-1} F(x_k)
A_k     = 2 I - J_k^{-1} F'(y_k)
z_k     = y_k - A_k J_k^{-1} F(y_k)
x_{k+1} = z_k - A_k J_k^{-1} F(z_k)
```

The implementations apply `A_k` to vectors without explicitly forming a
matrix-matrix product.
