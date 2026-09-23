#----------------------------------------------------------------------------
# PyTorch helper computing the Jacobian of the smooth-RKHS equilibrium function via automatic differentiation.
# (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
# E-mail: dozsa.tamas@sztaki.hu
#
# Last modified: 23.09.2026
#
# Refactored with the help of Claude Sonnet
#----------------------------------------------------------------------------

import torch
import scipy.io
from torch.func import jacrev

def formJac(c, lamb, xicmd, tlamb, xi_args):
    # Parse kernel callback function and create a torch tensor from everyhting
    xi = create_kernel_callback(xicmd, xi_args)
    
    c = torch.tensor(c, dtype=torch.float64).reshape(-1)
    lamb = torch.tensor(lamb, dtype=torch.float64).reshape(-1)
    tlamb = torch.tensor(tlamb, dtype=torch.float64, requires_grad=True).reshape(-1)

    # ROM order
    r = tlamb.shape[0]
    n = lamb.shape[0]

    # Evaluate kernel models G and Gr 
    G = lambda tl: evalKernelModel(c, lamb, tl, xi, r, n)
    Gr = lambda tl: projectAndEvalROM(c, lamb, tl, xi, r, n)
    
    # Evaluate 1st derivatives of each model
    dG = torch.autograd.functional.jacobian(G, tlamb, create_graph=True)
    dGr = torch.autograd.functional.jacobian(Gr, tlamb, create_graph=True)

    # Error functional
    E = dG.reshape(-1) - dGr.reshape(-1)

    # Now compute the Jacobian of E via forward-over-reverse autodiff
    J = jacrev(lambda t: (
        jacrev(G)(t).reshape(-1)
        - jacrev(Gr)(t).reshape(-1)
        ))(tlamb)

    ret = {
        'E' : E,
        'J' : J
    }

    return ret

''' 
Project and evaluate ROM
'''
def projectAndEvalROM(c, lamb, tlamb, xi, r, n):
    # Project G to current subspace
    Gram = buildGramMatrix(tlamb, xi, r)
    tc = computeProjCoeffs(c, lamb, tlamb, Gram, xi, r, n)
    Gr = evalKernelModel(tc, tlamb, tlamb, xi, r, r)
    return Gr

'''
Evaluate kernel model
'''    
def evalKernelModel(c, lamb, x, xi, r, n):
    K = xi(x[:, None], lamb[None, :])
    return K @ c

'''
Compute coefficients of projection in kernel basis
'''
def computeProjCoeffs(c, lamb, tlamb, Gram, xi, r, n):
    K = xi(tlamb[:, None], lamb[None, :])
    b = K @ c
    return torch.linalg.lstsq(Gram, b).solution
    

'''
Build a Gram matrix in order to project G to the subspace
defined by tlamb
'''
def buildGramMatrix(tlamb, xi, r):
    return xi(tlamb[:, None], tlamb[None, :])


'''
Create kernel callback from MATLAB string
'''
def create_kernel_callback(expr, args):
    
    # Declare additional variables needed by xi evaluation
    for field_name in args.keys():
        val = args[field_name]
        globals()[field_name] = val
    
    python_expr = expr.replace('.^', '**')
    python_expr = python_expr.replace('.*', '*')
    python_expr = python_expr.replace('./', '/')

    lambda_str = f"lambda x, y: {python_expr}" # Python command to create callback

    kernel_callback = eval(lambda_str)
    
    return kernel_callback

# FOR DEBUGGING PYTHON
if __name__=="__main__":
    pinput = scipy.io.loadmat('Common/MOR_methods/SmoothRKHS/data/pinput.mat')
    c = pinput["pinput"]["c"][0][0]
    lamb = pinput["pinput"]["lamb"][0][0]
    xistr = str(pinput["pinput"]["xistr"][0][0][0])
    tlamb0 = pinput["pinput"]["tlamb0"][0][0]
    xi_args = {"n" : 100}
    c = torch.tensor(c, dtype=torch.float64).reshape(-1)
    lamb = torch.tensor(lamb, dtype=torch.float64).reshape(-1)
    tlamb0 = torch.tensor(tlamb0, dtype=torch.float64, requires_grad=True).reshape(-1)
    # 1. Check shapes right after initialization
    print("c shape:", c.shape, "lamb shape:", lamb.shape, "tlamb0 shape:", tlamb0.shape)

    # 2. Extract internal states from both runs
    ret = formJac(c, lamb, xistr, tlamb0, xi_args)
    print("done")