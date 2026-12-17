"""Offline LP proposal for the all-period lower bound; outputs floating candidates only."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, eye, coo_matrix
from fractions import Fraction as Q

def solve(rho,floor,k=9,n=1024,weight=1.):
    mean=11/32
    d=(mean-floor)/(1-floor); s=((1-floor)/mean)**2
    # Word bits are the current binary gain and its k immediately preceding values.
    edges=np.arange(2**(k+1)); states=2**k; e=len(edges)
    lag=np.arange(1,k+1)
    now=edges%2
    local=np.array([now*((edges>>l)&1) for l in lag])
    turn=np.arange(n+1)*np.pi/n
    cosine=np.cos(turn); z=1+rho**2
    def kernel(c):
        return (z-2*rho*c)*(z*cosine-2*rho*c)/((z-2*rho*c*cosine)**2-4*rho*rho*(1-c*c)*(1-cosine*cosine))
    h=weight*kernel(2/3)+(1-weight)*kernel(-1/3)
    phi=np.vstack([np.ones(n+1),np.cos(np.outer(lag,turn))])
    # Rows: mass for word marginals, mean binary gain, k+1 Fourier moments, state balance (one redundant row).
    zero=csr_matrix((1,n+1))
    eq1=vstack([hstack([np.ones((1,e)),zero]),hstack([now[None,:],zero])])
    moments=hstack([vstack([csr_matrix((1,e)),csr_matrix(-s*local)]),csr_matrix(phi)])
    flow=coo_matrix((np.r_[np.ones(e),-np.ones(e)],(np.r_[edges//2,edges%states],np.tile(edges,2))),shape=(states,e)).tocsr()
    eq=vstack([eq1,moments,hstack([flow[:-1],csr_matrix((states-1,n+1))])],format='csr')
    rhs=np.r_[1,d,s*d*(1-d),np.full(k,-s*d*d),np.zeros(states-1)]
    out=linprog(np.r_[np.zeros(e),h],A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs')
    if not out.success: raise ValueError(out.message)
    # The reported lower bound is approximate until verified.
    return out.eqlin.marginals[:k+3], np.r_[out.eqlin.marginals[k+3:],0.]

def propose(rho,floor,depth=7,weight=Q(1)):
    reference, potential = solve(float(rho),float(floor),depth,1024,float(weight))
    return dict(scale=10**7,window=depth,weight=str(weight),
                multipliers=np.rint(reference*10**7).astype(int).tolist(),
                potential=np.rint(potential*10**7).astype(int).tolist())
