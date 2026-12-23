"""The hexagon: eigenvalues of H as linear functions, with rational coefficients recognized numerically, of g_0,g_2,g_4,g_6, rewritten in kappa,alpha,beta,gamma.
V=kappa+7 alpha w_0+7 beta w_2+gamma |<S>|^2 ; the same for the octahedron, the line, the ferromagnet in a field"""
import sympy as sp
from spinor import *
from fractions import Fraction as Fr
ka,al,be,ga=sp.symbols('kappa alpha beta gamma')
# g6=kappa+9 gamma, g4=g6-11 gamma, g2=g6+7 beta-18 gamma, g0=g6+7 alpha-21 gamma
g6=ka+9*ga; G={6:g6,4:g6-11*ga,2:g6+7*be-18*ga,0:g6+7*al-21*ga}
def q(x):
    f=Fr(float(x)).limit_denominator(5000); assert abs(float(f)-x)<1e-10; return sp.Rational(f.numerator,f.denominator)
def lin(M): return sp.expand(sum(q(M[F])*G[F] for F in PF))
def eig(z,v):
    v=v/np.linalg.norm(v); hv={F:hessian(z,coupling({K:float(K==F) for K in PF}))@v for F in PF}; lam={F:v@hv[F] for F in PF}
    assert max(np.linalg.norm(hv[F]-lam[F]*v) for F in PF)<1e-10; return lin(lam)
if __name__=='__main__':
    z=STATES['hexagon']
    for m in (3,2,1,0):
        for s in (1,-1):
            for part in (0,7):
                v=np.zeros(14); v[3-m+part]+=1; v[3+m+part]+=s
                if np.linalg.norm(v)>0: print('hexagon m=%d sign %+d %s:'%(m,s,'real' if part==0 else 'imag'),eig(z,v))
    for n in ('hexagon','octahedron','line'):
        z=STATES[n]; print(n,'V =',lin(weights(z)),' c_a^2 =',[sp.expand(eig(z,R(s@z))/2) if np.linalg.norm(s@z)>1e-9 else None for s in S],' N =',[q(np.vdot(s@z,s@z).real) for s in S])
    z=STATES['ferromagnet']; print('ferromagnet: critical fields',{m:sp.expand((G[6]-lin({F:2*np.einsum('abcd,b,d->ac',PF[F],z,z).real[3-m,3-m] for F in PF}))/(3-m)) for m in range(2,-4,-1)})
