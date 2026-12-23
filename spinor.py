"""Spin 3 condensates: interaction energy, Hessian, sound speeds.
Order of the basis: m=3,...,-3. Energy per particle n V/2, V(z)=sum_F g_F |P_F(z x z)|^2, F=0,2,4,6. Units hbar=m=n=1."""
import numpy as np
from sympy.physics.quantum.cg import CG
M=np.arange(3,-4,-1); D=7
def projection(F):
    T=np.zeros((D,)*4)
    for K in range(-F,F+1):
        v=np.array([[float(CG(3,int(p),3,int(q),F,K).doit()) if p+q==K else 0. for q in M] for p in M]); T+=np.einsum('ab,cd->abcd',v,v)
    return T
PF={F:projection(F) for F in (0,2,4,6)}
Sz=np.diag(M.astype(complex)); _u=np.diag([np.sqrt(12-m*(m+1)) for m in M[1:]],1); Sx=(_u+_u.T)/2+0j; Sy=(_u-_u.T)/2j; S=(Sx,Sy,Sz)
def coupling(g): return sum(g[F]*PF[F] for F in PF)
def weights(z): return {F:np.einsum('abcd,a,b,c,d',PF[F],z.conj(),z.conj(),z,z).real for F in PF}
def V(z,T): return np.einsum('abcd,a,b,c,d',T,z.conj(),z.conj(),z,z).real
R=lambda v:np.r_[v.real,v.imag]
def hessian(z,T):
    """matrix H of the quadratic form q on R^14, for the critical point z, |z|=1"""
    mu=V(z,T); A=2*np.einsum('abcd,b,d->ac',T,z.conj(),z)-mu*np.eye(D); B=np.einsum('abcd,c,d->ab',T,z,z)
    return np.block([[(A+B).real,(-A+B).imag],[(A+B).imag,(A-B).real]])
def refine(z,T,it=60):
    """Newton iteration for grad=0 on the sphere, with pseudoinverse along the orbit"""
    for _ in range(it):
        g=np.einsum('abcd,b,c,d->a',T,z.conj(),z,z); r=g-V(z,T)*z
        if np.linalg.norm(r)<1e-15: break
        d=np.linalg.pinv(hessian(z,T),rcond=1e-9)@R(r); z=z-(d[:D]+1j*d[D:]); z/=np.linalg.norm(z)
    return z
def sounds(z,T,dip=None,tol=1e-8):
    """1/c^2 are the eigenvalues of 2 H^+ on the real span of z, S_a z (when <S>=0). dip=(d,unit vector k): dipolar term"""
    H=hessian(z,T); W=np.array([R(z)]+[R(s@z) for s in S]).T; U,s,_=np.linalg.svd(W,full_matrices=False); U=U[:,s>tol]
    if dip is not None:
        d,k=dip; Y=np.array([R(s@z) for s in S]).T; k=np.array(k)/np.linalg.norm(k); H=H+2*d*Y@(3*np.outer(k,k)-np.eye(3))@Y.T
    X=U.T@np.linalg.pinv(H,rcond=1e-9)@U; e=np.linalg.eigvalsh(X); return np.sort(1/np.sqrt(2*e+0j)),np.linalg.eigvalsh(H)
def spin(z): return np.array([np.vdot(z,s@z).real for s in S])
def bogoliubov(z,T,k,dip=None):
    H=hessian(z,T)
    if dip is not None:
        d,q=dip; Y=np.array([R(s@z) for s in S]).T; q=np.array(q)/np.linalg.norm(q); H=H+2*d*Y@(3*np.outer(q,q)-np.eye(3))@Y.T
    J=np.block([[np.zeros((D,D)),np.eye(D)],[-np.eye(D),np.zeros((D,D))]]); w=np.linalg.eigvals(J@(H+k*k/2*np.eye(2*D))); return np.sort(w.imag[w.imag>1e-12]),abs(w.real).max()
def state(c):
    z=np.zeros(D,complex)
    for m,v in c.items(): z[3-m]=v
    return z/np.linalg.norm(z)
STATES={'hexagon':state({3:1,-3:1}),'octahedron':state({2:1,-2:-1}),'line':state({0:1}),'pyramid':state({3:2**.5,-2:3**.5}),'ferromagnet':state({3:1}),'F2':state({2:1}),
 'prism':state({3:5**.5,0:3,-3:-5**.5})}
