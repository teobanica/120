"""Largest quadrupole weight w_2 for a spin s, compared with the state (|s>+|-s>)/sqrt2"""
import numpy as np
from sympy.physics.quantum.cg import CG
from scipy.optimize import minimize
r=np.random.default_rng(0)
for s in range(1,9):
    M=range(s,-s-1,-1); D=2*s+1; C=np.array([[[float(CG(s,p,s,q,2,K).doit()) if p+q==K else 0. for q in M] for p in M] for K in range(-2,3)])
    f=lambda x:-(lambda z:(abs(np.einsum('kab,a,b->k',C,z,z))**2).sum()/np.vdot(z,z).real**2)(x[:D]+1j*x[D:])
    z=np.zeros(2*D); z[0]=z[D-1]=1; best=min((minimize(f,r.normal(size=2*D)) for _ in range(12)),key=lambda q:q.fun); y=best.x[:D]+1j*best.x[D:]
    print(s,'max %.6f'%-best.fun,'polygon %.6f'%-f(z),'formula %.6f'%(5*s*(2*s-1)/((s+1)*(2*s+1)*(2*s+3))))
