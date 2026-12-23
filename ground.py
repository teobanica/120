"""Ground states of chromium against a_0, and their sound speeds (contact forces, no field). Units: density 1, a=100 Bohr radii"""
from spinor import *
from scipy.optimize import minimize
a6=102.5
def cr(a0,a4=64.,a2=-7.): return {0:a0/100,2:a2/100,4:a4/100,6:a6/100}
def ground(g,n=40,seed=0):
    T=coupling(g); r=np.random.default_rng(seed); best=None
    def f(x):
        z=x[:7]+1j*x[7:]; N=np.vdot(z,z).real; G=np.einsum('abcd,b,c,d->a',T,z.conj(),z,z); v=np.vdot(z,G).real
        return v/N**2, 4*R(G)/N**2-4*v*x/N**3
    for _ in range(n):
        s=minimize(f,r.normal(size=14),jac=True,method='BFGS',options=dict(gtol=1e-11)); z=s.x[:7]+1j*s.x[7:]; z/=np.linalg.norm(z)
        if best is None or s.fun<best[0]-1e-12: best=(s.fun,z)
    return best

def boundary(a4): return (21*a4-10*a6)/11
if __name__=='__main__':
    for a4 in (64.,60.,56.):
        print('a4',a4,'boundary',boundary(a4))
        for a0 in (-50,0,5,10,13.5,20,24.5,28,30,35,40,45,48,50,55,60,80,100):
            T=coupling(cr(a0,a4)); e,z=ground(cr(a0,a4),50); z=refine(z,T); h=np.linalg.eigvalsh(hessian(z,T)); s=np.linalg.norm(spin(z))
            if s<1e-6: out=sounds(z,T)[0].real.round(4)
            else: k=2e-4; w=bogoliubov(z,T,k)[0]; out=['quadratic %.2f k^2'%(w[0]/k**2)]+list((w[1:3]/k).round(4))
            print('  a0',a0,'E-E_hex %.6f'%(e-V(STATES['hexagon'],T)),'|S| %.4f'%s,'7w0 %.4f'%(7*weights(z)[0]),'zero modes',int((abs(h)<1e-7).sum()),'sounds',out)
    T=coupling(cr(13.5,64.)); print('energies for chromium: state, 7w0, 7w2, |S|, V')
    for n,z in list(STATES.items())+[('|1>',state({1:1}))]: w=weights(z); print('  ',n,round(7*w[0],4),round(7*w[2],4),round(np.linalg.norm(spin(z)),4),round(V(z,T),4))
