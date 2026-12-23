"""Search for the best bound of w_2 by sums of squares (needs cvxpy). Numerical, used only to find the identity which is proved in squares.py"""
from spinor import *
import cvxpy as cp
from functools import lru_cache
@lru_cache(None)
def cg(a,p,b,q,F,K): return float(CG(a,p,b,q,F,K).doit()) if abs(K)<=F and p+q==K else 0.
Jm=np.zeros((D,D))
for m in range(-3,4): Jm[3-m,3+m]=(-1)**(3-m)
def couple(u,a,v,b,F):
    r=np.zeros(2*F+1,complex)
    for i,p in enumerate(range(a,-a-1,-1)):
        for j,q in enumerate(range(b,-b-1,-1)):
            if abs(p+q)<=F and u[i]!=0: r[F-p-q]+=cg(a,p,b,q,F,p+q)*u[i]*v[j]
    return r
rng=np.random.default_rng(2)
def grams(z):
    t=Jm@z.conj(); pair={F:couple(z,3,z,3,F) for F in (0,2,4,6)}; out={}
    for j in range(0,10):
        q=[couple(pair[F],F,t,3,j) for F in pair if abs(F-3)<=j<=F+3]
        q2=[couple(pair[F],F,z,3,j) for F in pair if abs(F-3)<=j<=F+3]
        if q: out['m',j]=np.array([[np.vdot(b,a).real for a in q] for b in q]); out['p',j]=np.array([[np.vdot(b,a).real for a in q2] for b in q2])
    return out,sum(np.vdot(pair[2],pair[2]).real for _ in [0])

pts=[]
for _ in range(120):
    z=rng.normal(size=7)+1j*rng.normal(size=7); z/=np.linalg.norm(z); pts.append((z,)+grams(z))
X={k:cp.Variable(v.shape,PSD=True) for k,v in pts[0][1].items()}; t=cp.Variable(); s=cp.Variable(nonneg=True)
print({k:v.shape for k,v in X.items()})
cons=[]
for z,g,w in pts: cons.append(t-w==sum(cp.sum(cp.multiply(X[k],g[k])) for k in X))
p=cp.Problem(cp.Minimize(t),cons); p.solve(solver=cp.CLARABEL); print('bound',p.status,t.value,25/84,t.value-25/84)
z=STATES['hexagon']; g,w=grams(z); print('hexagon w2',w)
for k in X:
    e=np.linalg.eigvalsh(X[k].value); 
    if e.max()>1e-6: print(k,e.round(5))
