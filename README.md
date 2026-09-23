# Norm-optimal Model Order Reduction in Reproducing Kernel Hilbert Spaces — Code

This repository contains the MATLAB/Python code for the numerical experiments in the paper

> **Norm-optimal model order reduction in reproducing kernel Hilbert spaces**
> Tamás Dózsa, Andrea Angino, Rolf Krause, Matthias Voigt (2026)

The paper develops a norm-optimal model order reduction (MOR) framework for reproducing kernel
Hilbert spaces (RKHSs): generalized necessary interpolatory optimality conditions, a Newton-type
MOR algorithm for RKHSs with differentiable kernels, and generalized Malmquist–Takenaka (GMT)
functions that give unitary transformations between separable RKHSs, extending the framework to
non-differentiable kernels. Section 7 ("Experiments") of the paper demonstrates the framework on
four problems, each corresponding to one subfolder here.

## Repository structure

```
Code/
├── Common/              Shared MATLAB utilities used by all four experiments
│   └── MOR_methods/     CDC / DirectRBF / SmoothRKHS solvers for the equilibrium function
├── Exp1_polyfit/        Section 7.1 — polynomial fitting
├── Exp2_SVM/            Section 7.2 — MOR on a support vector machine classifier
│   └── train_svm/       Python code that trains the SVM FOM consumed by Exp2_SVM.m
├── Exp3_NNs/            Section 7.3 — MOR on splines and ReLU networks
└── Exp4_PDE/            Section 7.4 — PDE discretization (Euler–Bernoulli beam)
```

Every experiment writes its results to an `Output/` folder inside its own directory
(`Exp2_SVM/Output/` also gets a `figures/` subfolder).

## Requirements

- **MATLAB** R2021a or newer (the codebase uses `arguments` validation blocks).
  - Signal Processing Toolbox — only for `Exp3_NNs.m` (uses `findpeaks`).
  - MATLAB's [Python interface](https://www.mathworks.com/help/matlab/matlab_external/install-supported-python-implementation.html) (`pyenv`), configured to point at a Python environment with PyTorch — only needed for `Exp1_polyfit.m` (it calls a PyTorch-based Jacobian routine, `Common/MOR_methods/SmoothRKHS/RKHSNewtonFJ.py`).
- **Python** 3.9+ for `Exp2_SVM/train_svm/` and `Exp4_PDE/Exp4_Euler_Beam.py`, with:
  `numpy`, `scipy`, `torch`, `scikit-learn`, `joblib`, `matplotlib`, `sympy`.

## Setup

1. Clone the repository.
2. In MATLAB, either add `Common/` (and its `MOR_methods` subfolders) to the path yourself, or
   just run the experiment scripts as described below — each one adds the paths it needs
   relative to its own location.
3. `Exp1_polyfit.m` and `Exp3_NNs.m` use relative paths that assume MATLAB's current folder is
   the experiment's own folder — `cd` into that folder (or open the script in the Editor and use
   Run, which does this automatically) before running it. `Exp2_SVM.m` and
   `SVM_ROM_Postprocess.m` locate their own folder automatically and can be run from anywhere.

## Running the experiments

### 7.1 Polynomial fitting — `Exp1_polyfit/`

```matlab
cd Exp1_polyfit
Exp1_polyfit
```

Fits a polynomial-RKHS full-order model to a synthetic dataset and reduces it both directly and
via the GMT transformation, comparing against best-fit polynomials of matching degree. Results
(fitted curves and pointwise errors) are written to `Exp1_polyfit/Output/`.

### 7.2 MOR on a support vector machine — `Exp2_SVM/`

This experiment has three steps: train the full-order SVM classifier, reduce it, then evaluate.

```bash
cd Exp2_SVM/train_svm
python train_FOM.py
```

Trains an RBF-kernel SVM on the BPS accelerometer dataset (`Exp2_SVM/data/BPS.mat`) and exports
the FOM as `Exp2_SVM/train_svm/trained_model/FOM.mat` (plus the exact train/test split used, into
`Exp2_SVM/data/`).

```matlab
cd Exp2_SVM
Exp2_SVM
```

Loads `FOM.mat` and computes both a direct (no-transform) ROM and a GMT-projected ROM, by default
for reduced orders `r = [30, 100, 200]`. Results are cached per `r` in
`Exp2_SVM/train_svm/trained_model/svm_roms_r<r>.mat`, so re-running only recomputes what's
missing or requested at a new `r`.

```matlab
cd Exp2_SVM
SVM_ROM_Postprocess([30 100 200])   % or SVM_ROM_Postprocess() for the same default
```

Evaluates the direct and projected ROMs against the train/test splits, checks the certificate
bounds from the paper, and exports the summary tables, the paper's LaTeX-ready long table, and
the certificate figures to `Exp2_SVM/Output/`.

### 7.3 MOR on splines and ReLU networks — `Exp3_NNs/`

```matlab
cd Exp3_NNs
Exp3_NNs
```

Generates a random ReLU-network full-order model, converts it to its exact kernel representation,
and compares the proposed RKHS-GMT reduction (with and without EIM-based initialization) against
free-knot-spline (EIM) fitting and structured network pruning, across a range of reduced orders.
Results are written to `Exp3_NNs/Output/`.

### 7.4 PDE discretization — `Exp4_PDE/`

```bash
cd Exp4_PDE
python Exp4_Euler_Beam.py
```

Uses the dual-weighted-residual (DWR) driven RKHS placement to solve a 1D Euler–Bernoulli beam
problem with an optimal kernel basis, and compares it against equidistant and manually adapted
cubic-Hermite FEM discretizations of matching and higher degrees of freedom. Results are written
to `Exp4_PDE/Output/`.

## The `Common/` folder

All four experiments share the RKHS/GMT machinery in `Common/`: kernel-slice Gram–Schmidt
orthogonalization, GMT-space transformations, and the equilibrium-function solvers (`CDC`,
`DirectRBF`, `SmoothRKHS`) used to find norm-optimal reduced-order kernel centers. A handful of
functions in `Common/` carry an `_SVM` suffix (e.g. `RKHS_GS_Chol_SVM.m`); these are variants
used only by `Exp2_SVM/` with slightly different regularization/truncation choices than the
versions the other three experiments use — kept separate rather than merged, since both were
independently validated against their respective experiments.
