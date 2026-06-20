# Advanced Optimization and Inverse Problems

A collection of numerical optimization projects focused on inverse problems, regularization, nonlinear least squares, PDE-constrained optimization, and sparse reconstruction.

The work combines mathematical derivations with numerical implementation in Python and FreeFEM-style finite element code. The projects cover both smooth and non-smooth optimization methods, including SVD-based regularization, Gauss-Newton iterations, adjoint-state gradient computation, Tikhonov regularization, and ISTA for sparse recovery.

---

## Project Contents

```text
.
├── TP1.pdf
├── TP2.pdf
├── TP3.pdf
├── Tp4.pdf
├── TP1,2,3.ipynb
├── TP4.ipynb
└── README.md
```

---

## Overview

This repository contains four advanced optimization practical works:

1. **TP1 - SVD and Tikhonov Regularization**
2. **TP2 - Gauss-Newton Method for Nonlinear Least Squares**
3. **TP3 - PDE-Constrained Inverse Problem and Diffusion Coefficient Reconstruction**
4. **TP4 - Sparse Reconstruction with ISTA and LASSO**

Together, these projects build a coherent path from classical linear inverse problems to nonlinear optimization, adjoint methods, and non-smooth sparse regularization.

---

## TP1 - Solving an Inverse Problem Using the SVD

Files:

```text
TP1.pdf
TP1,2,3.ipynb
```

### Objective

The first project studies a linear inverse problem:

```math
Ax = b,
```

where the matrix `A` is ill-conditioned. The goal is to understand why least-squares solutions become unstable under noise and how Tikhonov regularization stabilizes the reconstruction.

### Mathematical Problem

The matrix `A` is built from powers of a vector:

```math
t = (10^0, 10^{-1}, \ldots, 10^{-10}),
```

and the exact solution is:

```math
x_{\mathrm{exact}} = (1,1,\ldots,1)^T.
```

The exact data is:

```math
b_{\mathrm{exact}} = A x_{\mathrm{exact}}.
```

Noise is then added:

```math
b_{\delta} = b_{\mathrm{exact}} + \delta b_{\mathrm{exact}} \odot \eta.
```

### Least-Squares Solution

The least-squares problem is:

```math
\min_x \|Ax - b_{\delta}\|^2.
```

Using the singular value decomposition:

```math
A = U \Sigma V^T,
```

the least-squares solution can be written as:

```math
x_{\mathrm{LS}} =
\sum_i \frac{u_i^T b_{\delta}}{\sigma_i} v_i.
```

Small singular values amplify the noise, making the solution unstable.

### Tikhonov Regularization

To stabilize the inversion, the project solves:

```math
\min_x \frac{1}{2}\|Ax-b_{\delta}\|^2
+ \frac{\epsilon^2}{2}\|x\|^2.
```

The Tikhonov solution is:

```math
x_{\epsilon}
=
\sum_i
\frac{\sigma_i}{\sigma_i^2+\epsilon^2}
(u_i^T b_{\delta})v_i.
```

### What Is Implemented

- construction of the ill-conditioned matrix
- exact and noisy data generation
- SVD decomposition
- least-squares solution
- Tikhonov regularized solution
- study of several regularization parameters
- residual norm and solution norm computation
- L-curve analysis
- visualization of reconstructed solutions

### Main Lessons

- least squares is unstable for ill-conditioned inverse problems
- small singular values amplify noise
- Tikhonov regularization balances data fitting and stability
- the L-curve helps identify a good regularization parameter

### Requirements

```text
numpy
matplotlib
```

---

## TP2 - Gauss-Newton Method for a Nonlinear Inverse Problem

Files:

```text
TP2.pdf
TP1,2,3.ipynb
```

### Objective

This project studies nonlinear least-squares optimization using the Gauss-Newton method. The application is parameter estimation for a Michaelis-Menten biological model relating substrate concentration and reaction rate.

### Mathematical Model

The model is:

```math
y = \frac{\alpha x}{\beta + x},
```

where:

- `alpha` represents the maximal reaction rate
- `beta` represents the Michaelis constant

The objective function is:

```math
F(\alpha,\beta)
=
\frac{1}{2}\sum_i r_i(\alpha,\beta)^2,
```

with residuals:

```math
r_i(\alpha,\beta)
=
y_i - \frac{\alpha x_i}{\beta+x_i}.
```

### Jacobian

The analytical Jacobian is derived using:

```math
\frac{\partial r_i}{\partial \alpha}
=
-\frac{x_i}{\beta+x_i},
```

and

```math
\frac{\partial r_i}{\partial \beta}
=
\frac{\alpha x_i}{(\beta+x_i)^2}.
```

### Gauss-Newton Update

At each iteration, the method solves:

```math
(J^T J)d = -J^T r,
```

then updates:

```math
(\alpha_{k+1},\beta_{k+1})
=
(\alpha_k,\beta_k) + d.
```

### What Is Implemented

- experimental Michaelis-Menten data
- residual function
- analytical Jacobian
- Gauss-Newton iteration
- stopping criterion based on step norm
- convergence history
- fitted curve visualization

### Main Lessons

- Gauss-Newton is efficient for smooth nonlinear least-squares problems
- analytical Jacobians improve accuracy and stability
- the objective decreases as the fitted model approaches the data
- nonlinear inverse problems require iterative optimization

### Requirements

```text
numpy
matplotlib
```

---

## TP3 - PDE-Constrained Inverse Problem: Diffusion Coefficient Reconstruction

Files:

```text
TP3.pdf
TP1,2,3.ipynb
```

### Objective

This project studies an inverse problem governed by an elliptic partial differential equation. The goal is to reconstruct an unknown diffusion coefficient `a(x)` from boundary observations of the PDE solution.

### Forward Problem

The governing equation is:

```math
-\nabla \cdot (a \nabla u) = f
\quad \text{in } \Omega,
```

with mixed boundary conditions:

```math
u = 0
\quad \text{on } \Gamma_D,
```

and

```math
a \frac{\partial u}{\partial n} = g
\quad \text{on } \Gamma_N.
```

The observation data is the trace of the solution on the Neumann boundary:

```math
d_{\mathrm{obs}} = u_{\mathrm{exact}}|_{\Gamma_N}.
```

### Part 1: Synthetic Data Generation

A reference solution is generated using:

- exact coefficient `a_ex = 2`
- finite element discretization
- higher-order `P2` elements
- a fine mesh

This solution is used as synthetic observation data for the inverse problem.

### Part 2: Reconstruction of a Constant Coefficient

The coefficient is first assumed to be a scalar. The minimization problem is:

```math
J(a)
=
\frac{1}{2}
\int_{\Gamma_N}
(u(a)-d_{\mathrm{obs}})^2 ds.
```

The gradient is computed using an adjoint problem:

```math
-\nabla \cdot (a\nabla p) = 0,
```

with boundary condition driven by:

```math
u - d_{\mathrm{obs}}.
```

The reduced gradient is:

```math
\frac{dJ}{da}
=
-
\int_{\Omega}
\nabla u \cdot \nabla p.
```

The update is:

```math
a_{k+1}
=
a_k - \eta \frac{dJ}{da}.
```

### Part 3: Reconstruction of a Spatially Varying Coefficient

The coefficient is then reconstructed as a function `a(x)`. Because this problem is ill-posed, Tikhonov regularization is added:

```math
J(a)
=
\frac{1}{2}
\int_{\Gamma_N}
(u(a)-d_{\mathrm{obs}})^2 ds
+
\frac{\epsilon^2}{2}
\int_{\Omega}
(a-a_0)^2 dx.
```

The functional gradient becomes:

```math
\frac{\delta J}{\delta a}
=
-\nabla u \cdot \nabla p
+
\epsilon^2(a-a_0).
```

### Part 4: Reconstruction with Noisy Data

The observation data is perturbed:

```math
d_{\mathrm{obs}}^{\mathrm{noisy}}
=
u_{\mathrm{exact}} + \xi.
```

The same regularized inverse formulation is used, showing the importance of stabilization when data is noisy.

### What Is Implemented

- finite element mesh generation
- forward elliptic PDE solve
- synthetic data generation
- adjoint PDE solve
- scalar diffusion coefficient reconstruction
- spatial diffusion coefficient reconstruction
- Tikhonov regularization
- noisy-data reconstruction
- gradient descent updates
- FreeFEM-style finite element implementation

### Main Lessons

- PDE-constrained inverse problems require repeated forward and adjoint solves
- adjoint methods provide efficient gradient computation
- reconstructing a function is more ill-posed than reconstructing a scalar
- Tikhonov regularization stabilizes spatial coefficient reconstruction
- noisy data makes regularization essential

### Requirements

The notebook contains FreeFEM-style code blocks and Python analysis.

Main requirements:

```text
FreeFEM++
numpy
matplotlib
```

If running the finite element PDE reconstruction directly, FreeFEM++ is required.

---

## TP4 - Parsimonious Reconstruction and ISTA

Files:

```text
Tp4.pdf
TP4.ipynb
```

### Objective

This project studies sparse signal reconstruction from noisy underdetermined linear measurements. The main method is ISTA, the Iterative Shrinkage-Thresholding Algorithm, applied to the LASSO problem.

### Inverse Problem

The observation model is:

```math
y = Ax^\star + \epsilon,
```

where:

- `x_star` is a sparse signal in `R^n`
- `A` is a Gaussian measurement matrix in `R^{m x n}`
- `m < n`, so the problem is underdetermined
- `epsilon` is Gaussian noise

In the notebook:

```text
n = 200
m = 80
k = 10
```

so only 10 entries of the true signal are nonzero.

### Least-Squares Non-Uniqueness

The standard least-squares problem is:

```math
\min_x \frac{1}{2}\|Ax-y\|^2.
```

The normal equation is:

```math
A^T A x = A^T y.
```

Since `m < n`, the matrix `A^T A` is singular, so the solution is not unique.

The notebook verifies:

- `rank(A) <= m < n`
- `A^T A` is singular
- `A A^T` is invertible when `A` has full row rank
- `x_dagger = A^T(A A^T)^{-1}y` is the minimum-norm least-squares solution

### LASSO Formulation

To recover a sparse solution, the project solves:

```math
\min_x
\frac{1}{2}\|Ax-y\|^2
+
\tau \|x\|_1.
```

The `L1` norm promotes sparsity.

### ISTA Algorithm

Let:

```math
f(x)=\frac{1}{2}\|Ax-y\|^2.
```

The gradient is:

```math
\nabla f(x)
=
A^T(Ax-y).
```

The Lipschitz constant is:

```math
L = \|A^T A\|_2.
```

ISTA performs:

```math
x^{k+1}
=
S_{\tau/L}
\left(
x^k - \frac{1}{L}A^T(Ax^k-y)
\right),
```

where `S` is the soft-thresholding operator:

```math
S_{\lambda}(z)
=
\mathrm{sign}(z)\max(|z|-\lambda,0).
```

### What Is Implemented

- sparse signal generation
- random Gaussian measurement matrix
- noisy measurements
- rank analysis of `A`, `A^T A`, and `A A^T`
- minimum-norm least-squares solution
- soft-thresholding operator
- ISTA algorithm
- convergence plotting
- signal reconstruction visualization
- influence of the regularization parameter `tau`
- normalized root mean square error
- comparison with:
  - no regularization
  - LASSO / ISTA
  - L2 / Ridge regularization

### Main Reported Result

The notebook shows that `tau = 0.1` gives the best compromise:

- reconstructs approximately 9 nonzero entries out of 10
- gives much lower normalized error than unregularized gradient descent
- avoids the overfitting behavior of non-sparse reconstructions

The reported comparison is:

```text
ISTA / LASSO NRMSE: about 0.09
L2 / Ridge NRMSE: about 0.73
No regularization NRMSE: about 0.73
```

### Main Lessons

- underdetermined least-squares problems have infinitely many solutions
- minimum-norm solutions are not necessarily sparse
- `L1` regularization promotes sparsity
- ISTA combines a gradient step with a proximal soft-thresholding step
- the choice of `tau` controls the trade-off between sparsity and data fidelity

### Requirements

```text
numpy
matplotlib
```

---

## Global Requirements

### Python Requirements

```text
python>=3.10
numpy
matplotlib
jupyter
```

Install with:

```bash
pip install numpy matplotlib jupyter
```

### FreeFEM++ Requirement

TP3 contains finite element PDE-constrained optimization code written in FreeFEM-style syntax. To run the PDE reconstruction parts, install:

```text
FreeFEM++
```

FreeFEM++ is used for:

- mesh generation
- finite element spaces
- forward elliptic PDE solves
- adjoint PDE solves
- coefficient reconstruction

---

## Scientific Topics

This repository covers:

- advanced optimization
- inverse problems
- least-squares methods
- singular value decomposition
- ill-posed problems
- Tikhonov regularization
- L-curve analysis
- nonlinear least squares
- Gauss-Newton method
- parameter estimation
- PDE-constrained optimization
- adjoint-state methods
- finite element methods
- diffusion coefficient reconstruction
- noisy inverse problems
- sparse recovery
- LASSO
- proximal algorithms
- ISTA
- soft-thresholding
- ridge regularization

---

## Recommended Reading Order

1. **TP1 - SVD and Tikhonov Regularization**  
   Start here to understand instability and regularization in linear inverse problems.

2. **TP2 - Gauss-Newton Method**  
   Move to nonlinear least-squares and parameter estimation.

3. **TP3 - PDE-Constrained Inverse Problem**  
   Study adjoint methods and finite element coefficient reconstruction.

4. **TP4 - ISTA and Sparse Reconstruction**  
   Finish with non-smooth optimization and sparse inverse problems.

---

## Repository Structure

```text
.
├── TP1.pdf                  # SVD and Tikhonov regularization report
├── TP2.pdf                  # Gauss-Newton nonlinear least-squares report
├── TP3.pdf                  # PDE-constrained inverse problem report
├── Tp4.pdf                  # ISTA and sparse reconstruction report
├── TP1,2,3.ipynb            # Notebook containing TP1, TP2, and TP3 code
├── TP4.ipynb                # Notebook for sparse reconstruction and ISTA
└── README.md
```

---

## Author

Abou Bakr Al Ajami  
