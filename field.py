"""Condensate in a weak field p: minimum of V/2-p S_z over all states. When does the fully magnetized state stop being the ground state?"""
from spinor import *
from scipy.optimize import minimize
def low(T,p,n=25,seed=0):
    r=np.random.default_rng(seed); b=9
    def f(x):
        z=x[:7]+1j*x[7:]; N=np.vdot(z,z).real; G=np.einsum('abcd,b,c,d->a',T,z.conj(),z,z); v=np.vdot(z,G).real; s=np.vdot(z,Sz@z).real
        return v/2/N**2-p*s/N, 2*R(G)/N**2-2*v*x/N**3-p*(2*R(Sz@z)/N-2*s*x/N**2)
    for _ in range(n):
        q=minimize(f,r.normal(size=14),jac=True,method='BFGS',options=dict(gtol=1e-12)); 
        if q.fun<b-1e-13: b=q.fun; z=(q.x[:7]+1j*q.x[7:])/np.linalg.norm(q.x)
    return b,z
def saturation(a,b,c): return 3*c-5*b/6+max(-a+5*b/12,0)/3
if __name__=='__main__':
    from neighbor import params
    for a4,a0 in ((64.,13.5),(56.,13.5),(64.,-60.),(64.,35.)):
        g={0:a0/100,2:-.07,4:a4/100,6:1.025}; T=coupling(g); p=saturation(*params(g)[1:]); print('a4',a4,'a0',a0,'saturation field',round(p,6))
        for q in (.98,.999,1.,1.02): b,z=low(T,q*p); print('   p/p_sat',q,'energy minus energy of |3>: %.2e'%(b-1.025/2+3*q*p),'|z|',abs(z).round(3))
    T=coupling({0:.135,2:-.07,4:.64,6:1.025})
    for p in (.01,.05,.1,.14): z=low(T,p)[1]; print('   p',p,'|z|',abs(z).round(3),'S',spin(z).round(3),'7w0',round(7*weights(z)[0],4))
