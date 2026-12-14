"""Normal equations for the time derivative of a chart reconstruction."""
import torch


def jet_inverse(A,dA,T,dT,r):
    """Mean squared speed residual for C of shape (p,d), in feature-major order.

    The correction to the velocity is dT @ C.T @ a + T @ C.T @ da.
    Contract observation channels first, so no feature-by-channel tensor is needed.
    """
    n,p = A.shape
    d = T.size(-1)
    if T.ndim!=3 or T.size(0)!=n or dA.shape!=A.shape or dT.shape!=T.shape or r.shape!=T.shape[:2]:
        raise ValueError('Inconsistent feature, Jacobian or residual shapes.')
    H = A.new_empty(p*d,p*d)
    if not n:
        return H.zero_(),A.new_zeros(p,d)

    L,R = dT.transpose(1,2),T.transpose(1,2)
    aa,ad,dd = L@dT,L@T,R@T
    b = -A.T@(L@r[...,None]).squeeze(-1)-dA.T@(R@r[...,None]).squeeze(-1)
    for i in range(d):
        for j in range(i,d):
            # The second mixed term uses the transpose of dT.T @ T.
            block = A.T@(A*aa[:,i,j,None]+dA*ad[:,i,j,None])
            block = block+dA.T@(A*ad[:,j,i,None]+dA*dd[:,i,j,None])
            if i==j:
                block = (block+block.T)*.5
            H[i::d,j::d] = block
            if i!=j:
                H[j::d,i::d] = block.T
    return H/n,b/n
