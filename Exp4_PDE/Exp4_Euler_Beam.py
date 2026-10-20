#----------------------------------------------------------------------------
# Experiment 4: DWR-driven optimal RKHS placement for a 1D Euler-Bernoulli beam, compared against cubic-Hermite FEM.
# (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
# E-mail: dozsa.tamas@sztaki.hu
#
# Last modified: 23.09.2026
#
# Refactored with the help of Claude Sonnet
#----------------------------------------------------------------------------

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
import sympy as sp
import time

# =====================================================================
# 1. ANALYTICAL TARGET SOLUTION & EXACT DERIVATION OF f(x)
# =====================================================================
xc_val = 0.75
sigma_val = 0.05

x_sym, xc_sym, sigma_sym = sp.symbols('x xc sigma')
G_sym = (x_sym**2) * ((1.0 - x_sym)**2) * sp.exp(-((x_sym - xc_sym)**2) / (2 * sigma_sym**2))

# Symbolic 4th derivative f(x) = d4G/dx4
f_sym = sp.diff(G_sym, x_sym, 4)

# Lambdify for machine-precision vectorized numpy evaluation
G_exact = sp.lambdify(x_sym, G_sym.subs({xc_sym: xc_val, sigma_sym: sigma_val}), 'numpy')
f_exact = sp.lambdify(x_sym, f_sym.subs({xc_sym: xc_val, sigma_sym: sigma_val}), 'numpy')

def G(x):
    return G_exact(x)

def f(x):
    return f_exact(x)

# =====================================================================
# 2. SMOOTH RKHS KERNEL & DWR REPRESENTERS
# =====================================================================
def K(x, y):
    min_xy = np.minimum(x, y)
    max_xy = np.maximum(x, y)
    return 0.5 * (min_xy**2) * max_xy - (1.0/6.0) * (min_xy**3)

def dK_dy(x, y):
    return np.where(x <= y, 0.5 * x**2, x*y - 0.5 * y**2)

def d2K_dy2(x, y):
    return np.maximum(0.0, x - y)

def dK_dx(x, y):
    return np.where(x <= y, x*y - 0.5*x**2, 0.5*y**2)

def d2K_dx2(x, y):
    return np.where(x <= y, y - x, 0.0)

def d2K_dxdy(x, y):
    return np.minimum(x, y)

# =====================================================================
# 3. HIGH-ACCURACY DWR INTEGRATION ENGINE
# =====================================================================
# Passing points=[lambda_val] forces quad to handle the kink in the 3rd derivative at x = lambda
def _compute_dwr(lambda_val, kernel_slice):
    val, _ = quad(
        lambda x: f(x) * kernel_slice(x, lambda_val),
        0.0, 1.0,
        points=[lambda_val],
        epsabs=1e-13,
        epsrel=1e-13,
        limit=200
    )
    return val

def compute_G_DWR(lambda_val):
    return _compute_dwr(lambda_val, K)

def compute_G_prime_DWR(lambda_val):
    return _compute_dwr(lambda_val, dK_dy)

def compute_G_double_prime_DWR(lambda_val):
    return _compute_dwr(lambda_val, d2K_dy2)

# =====================================================================
# 4. PRIMAL SOLVER AND DWR-DRIVEN JACOBIAN
# =====================================================================
def solve_projection(nodes):
    N = len(nodes)
    A = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            A[i, j] = K(nodes[i], nodes[j])
            
    # DWR RHS evaluation
    g = np.array([compute_G_DWR(node) for node in nodes])
    c = np.linalg.lstsq(A, g, rcond=None)[0]
    return c, A

def eval_Gr(x, nodes, c):
    return sum(c[j] * K(x, nodes[j]) for j in range(len(nodes)))

def eval_Gr_prime(x, nodes, c):
    return sum(c[j] * dK_dx(x, nodes[j]) for j in range(len(nodes)))

def compute_equilibrium_and_jacobian(nodes):
    N = len(nodes)
    c, A = solve_projection(nodes)
    
    # 1. DWR Equilibrium Vector D_k
    D = np.zeros(N)
    G_prime_dwr = np.array([compute_G_prime_DWR(node) for node in nodes])
    for k in range(N):
        D[k] = G_prime_dwr[k] - eval_Gr_prime(nodes[k], nodes, c)
        
    # 2. Sensitivities dc_j / dlambda_m
    dc_dlambda = np.zeros((N, N))
    for m in range(N):
        dg_dlambda_m = np.zeros(N)
        dg_dlambda_m[m] = G_prime_dwr[m]
        
        dA_dlambda_m = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if i == m and j == m:
                    dA_dlambda_m[i, j] = dK_dx(nodes[m], nodes[m]) + dK_dy(nodes[m], nodes[m])
                elif i == m:
                    dA_dlambda_m[i, j] = dK_dx(nodes[m], nodes[j])
                elif j == m:
                    dA_dlambda_m[i, j] = dK_dy(nodes[i], nodes[m])
                    
        rhs = dg_dlambda_m - dA_dlambda_m.dot(c)
        dc_dlambda[:, m] = np.linalg.lstsq(A, rhs, rcond=None)[0]
        
    # 3. Assemble Jacobian Matrix J_D
    J_D = np.zeros((N, N))
    G_double_prime_dwr = np.array([compute_G_double_prime_DWR(node) for node in nodes])
    for k in range(N):
        for m in range(N):
            sum_dc = sum(dc_dlambda[j, m] * dK_dx(nodes[k], nodes[j]) for j in range(N))
            if k == m:
                J_D[k, k] = G_double_prime_dwr[k] - sum_dc \
                            - c[k] * d2K_dxdy(nodes[k], nodes[k]) \
                            - sum(c[j] * d2K_dx2(nodes[k], nodes[j]) for j in range(N))
            else:
                J_D[k, m] = - sum_dc - c[m] * d2K_dxdy(nodes[k], nodes[m])
                
    return D, J_D

# =====================================================================
# 5. EXECUTE DWR OPTIMIZATION FOR RKHS (N=5)
# =====================================================================
rkhs_nodes = np.linspace(0.6, 0.9, 5)
rkhs_nodes_orig = rkhs_nodes
print(f"Initial RKHS Nodes: {rkhs_nodes}\n")
start_time = time.perf_counter()
for iteration in range(200):
    D, J_D = compute_equilibrium_and_jacobian(rkhs_nodes)
    norm_res = np.linalg.norm(D)
    print(f"Iter {iteration:2d}: ||D(Lambda)|| = {norm_res:.2e}")
    
    if norm_res < 1e-10:
        print("\nDWR Optimality Conditions Satisfied!")
        break
        
    delta = np.linalg.solve(J_D, D)
    rkhs_nodes = np.sort(np.clip(rkhs_nodes - 0.1*delta, 0.01, 0.99))

rkhs_nodes = np.concatenate(([0.0], rkhs_nodes, [1.0]))
rkhs_nodes_orig = np.concatenate(([0.0], rkhs_nodes_orig, [1.0]))
c_opt, _ = solve_projection(rkhs_nodes)
end_time = time.perf_counter()
x_dense = np.linspace(0.0, 1.0, 1000)
y_rkhs = np.array([eval_Gr(x, rkhs_nodes, c_opt) for x in x_dense])
rkhs_error = np.linalg.norm(G(x_dense) - y_rkhs) / np.linalg.norm(G(x_dense))

# Verify exact interpolation at the optimized nodes
nodal_interpolation_errors = np.abs(G(rkhs_nodes) - np.array([eval_Gr(n, rkhs_nodes, c_opt) for n in rkhs_nodes]))
print("\n--- Interpolation Accuracy Check ---")
print(f"Max Nodal Interpolation Error: {np.max(nodal_interpolation_errors):.2e}")
print(f"Run time: {end_time-start_time:.2e}")

# =====================================================================
# 6. CUBIC HERMITE FEM ENGINE & BENCHMARKS
# =====================================================================
def get_hermite_interpolant(mesh, x_dense, G_func, dG_func):
    """
    Constructs a C1 cubic Hermite spline interpolant across [0, 1].
    """
    # Enforce knots strictly at 0 and 1
    mesh = np.asarray(mesh, dtype=float)
    if mesh[0] != 0.0 or mesh[-1] != 1.0:   
        mesh = np.unique(np.clip(mesh, 0.0, 1.0))
        if mesh[0] != 0.0: mesh = np.insert(mesh, 0, 0.0)
        if mesh[-1] != 1.0: mesh = np.append(mesh, 1.0)
        
    M = len(mesh) - 1
    y_fem = np.zeros_like(x_dense)
    
    for i in range(M):
        x0, x1 = mesh[i], mesh[i+1]
        h = x1 - x0
        
        # Nodal values and slopes (via DWR)
        y0, dy0 = G_func(x0), dG_func(x0)
        y1, dy1 = G_func(x1), dG_func(x1)
        
        # Select evaluation points within the current element [x0, x1]
        if i == M - 1:
            mask = (x_dense >= x0) & (x_dense <= x1 + 1e-12)
        else:
            mask = (x_dense >= x0) & (x_dense < x1)
            
        t = (x_dense[mask] - x0) / h
        
        # Cubic Hermite basis polynomials
        h00 =  2 * t**3 - 3 * t**2 + 1
        h10 =      t**3 - 2 * t**2 + t
        h01 = -2 * t**3 + 3 * t**2
        h11 =      t**3 -     t**2
        
        # Local polynomial reconstruction
        y_fem[mask] = y0 * h00 + h * dy0 * h10 + y1 * h01 + h * dy1 * h11
        
    return y_fem

# A. Equidistant FEM
fem_equi_mesh = np.linspace(0, 1, 7)
y_fem_equi = get_hermite_interpolant(fem_equi_mesh, x_dense, G, compute_G_prime_DWR)
fem_equi_error = np.linalg.norm(G(x_dense) - y_fem_equi) / np.linalg.norm(G(x_dense))
M_equi = len(fem_equi_mesh) - 1

# B. Adapted FEM (clustered around peak x=0.75, plus 0 and 1)
fem_adapted_mesh = np.linspace(0, 1, 6)
fem_adapted_mesh = np.concatenate((fem_adapted_mesh,
                                   np.expand_dims(np.array((fem_adapted_mesh[-3] + fem_adapted_mesh[-2])/2), axis=0)))
fem_adapted_mesh = np.sort(fem_adapted_mesh)
y_fem_adapted = get_hermite_interpolant(fem_adapted_mesh, x_dense, G, compute_G_prime_DWR)
fem_adapted_error = np.linalg.norm(G(x_dense) - y_fem_adapted) / np.linalg.norm(G(x_dense))
M_adapted = len(fem_adapted_mesh) - 1

# C. Dense Equidistant FEM matching RKHS error level
M_dense = 12
fem_dense_mesh = np.linspace(0, 1, M_dense)
y_fem_dense = get_hermite_interpolant(fem_dense_mesh, x_dense, G, compute_G_prime_DWR)
dense_error = np.linalg.norm(G(x_dense) - y_fem_dense) / np.linalg.norm(G(x_dense))
    
# =====================================================================
# 7. COMPARISON PLOT
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
fig.suptitle('DWR-Driven Optimal RKHS vs. Cubic Hermite FEM (High-Precision DWR Integration)', fontsize=15, fontweight='bold')

# Panel 1: DWR RKHS (N=5)
axes[0, 0].plot(x_dense, G(x_dense), 'k-', label='True Solution $G(x)$', linewidth=2.5)
axes[0, 0].plot(x_dense, y_rkhs, 'r--', label='DWR-RKHS Solution ($N=5$)', linewidth=2)
axes[0, 0].scatter(rkhs_nodes, G(rkhs_nodes), color='red', s=80, zorder=5, label='DWR Optimal Nodes')
axes[0, 0].scatter(rkhs_nodes_orig, G(rkhs_nodes_orig), color='green', s=80, zorder=5, label='Initial Nodes')
axes[0, 0].set_title(f'Proposed DWR-RKHS (5 free nodes)\nRelative $L^2$ Error: {rkhs_error:.2e}')
axes[0, 0].grid(True)
axes[0, 0].legend(loc='upper left')

# Panel 2: Equidistant FEM
axes[0, 1].plot(x_dense, G(x_dense), 'k-', label='True Solution $G(x)$', linewidth=2.5)
axes[0, 1].plot(x_dense, y_fem_equi, 'b--', label=f'FEM ($M={M_equi}$ elements)', linewidth=2)
axes[0, 1].scatter(fem_equi_mesh, G(fem_equi_mesh), color='blue', s=60, zorder=5, label='Equi. Nodes')
axes[0, 1].set_title(f'Equidistant FEM ({M_equi+1} nodes)\nRelative $L^2$ Error: {fem_equi_error:.2e}')
axes[0, 1].grid(True)
axes[0, 1].legend(loc='upper left')

# Panel 3: Adapted FEM
axes[1, 0].plot(x_dense, G(x_dense), 'k-', label='True Solution $G(x)$', linewidth=2.5)
axes[1, 0].plot(x_dense, y_fem_adapted, 'g--', label=f'Adapted FEM ($M={M_adapted}$ elements)', linewidth=2)
axes[1, 0].scatter(fem_adapted_mesh, G(fem_adapted_mesh), color='green', s=60, zorder=5, label='Adapted Nodes')
axes[1, 0].set_title(f'Manually Adapted FEM ({M_adapted+1} nodes)\nRelative $L^2$ Error: {fem_adapted_error:.2e}')
axes[1, 0].grid(True)
axes[1, 0].legend(loc='upper left')

# Panel 4: Dense Equidistant FEM
axes[1, 1].plot(x_dense, G(x_dense), 'k-', label='True Solution $G(x)$', linewidth=2.5)
axes[1, 1].plot(x_dense, y_fem_dense, 'm--', label=f'Dense FEM ($M={M_dense}$ elements)', linewidth=2)
axes[1, 1].scatter(fem_dense_mesh, G(fem_dense_mesh), color='magenta', s=60, zorder=5, label='Dense Nodes')
axes[1, 1].set_title(f'High-Resolution Equidistant FEM ({M_dense} nodes)\nRelative $L^2$ Error: {dense_error:.2e}')
axes[1, 1].grid(True)
axes[1, 1].legend(loc='upper left')

for ax in axes[1, :]:
    ax.set_xlabel('Domain $x$')
for ax in axes[:, 0]:
    ax.set_ylabel('$u(x)$')

plt.tight_layout(rect=[0, 0, 1, 0.95])

# =====================================================================
# 8. EXPORT RESULTS
# =====================================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(script_dir, "Output")
os.makedirs(output_dir, exist_ok=True)

# Export dense comparison curves (the solid/dashed lines in Panels 1-4)
curves = np.column_stack((x_dense, G(x_dense), y_rkhs, y_fem_equi, y_fem_adapted, y_fem_dense))
np.savetxt(os.path.join(output_dir, 'pde_curves.csv'), curves, delimiter=',',
           header='x,G_true,y_rkhs,y_fem_equi,y_fem_adapted,y_fem_dense', comments='')
print("Data successfully exported to Output/pde_curves.csv!")

# Export node locations (the scatter markers in Panels 1-4)
def export_nodes(filename, nodes):
    data = np.column_stack((nodes, G(nodes)))
    np.savetxt(os.path.join(output_dir, filename), data, delimiter=',',
               header='x,G_true', comments='')
    print(f"Data successfully exported to Output/{filename}!")

export_nodes('pde_nodes_rkhs.csv', rkhs_nodes)
export_nodes('pde_nodes_fem_equi.csv', fem_equi_mesh)
export_nodes('pde_nodes_fem_adapted.csv', fem_adapted_mesh)
export_nodes('pde_nodes_fem_dense.csv', fem_dense_mesh)

plt.show()

print("\n--- Final Comparison Summary ---")
print(f"{'Proposed DWR-RKHS (N=5)':<28} DoFs = {5:<4d} | Rel. L2 Error = {rkhs_error:.5e}")
print(f"{f'Equidistant FEM (M={M_equi})':<28} DoFs = {2*M_equi:<4d} | Rel. L2 Error = {fem_equi_error:.5e}")
print(f"{f'Manually Adapted FEM (M={M_adapted})':<28} DoFs = {2*M_adapted:<4d} | Rel. L2 Error = {fem_adapted_error:.5e}")
print(f"{f'Dense Equidistant FEM (M={M_dense})':<28} DoFs = {2*M_dense:<4d} | Rel. L2 Error = {dense_error:.5e}")