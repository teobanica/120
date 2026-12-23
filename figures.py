"""Coordinates of the plots (TikZ)"""
from spinor import *
from ground import cr,ground,boundary
from neighbor import table,params
def path(p): return ' '.join('(%.3f,%.4f)'%t for t in p)
def hexs(g): k,a,b,c=params(g); return np.sqrt([1.5*c-a,9*c-a-25*b/12,k+a+25*b/12])
if __name__=='__main__':
    A=np.linspace(-10,29,14); H=np.array([hexs(cr(x,64.)) for x in A])
    for i in range(3): print('hexagon curve',i,path(zip(A,H[:,i])))
    A=np.r_[np.linspace(29.001,45,9),46.5,47.5,48.3,48.9,49.3,49.45,3665/74-1e-9]; B=[]
    from neighbor import formulas
    B=[(*np.sqrt(formulas(*params(cr(x,64.))[1:])),table(x,64.)[2]**.5) for x in A]
    for i,n in ((0,'axial'),(1,'transverse'),(2,'density')): print('neighbor',n,path(zip(A,[t[i] for t in B])))
    for x in (50.,55.,60.,70.):
        T=coupling(cr(x,64.)); z=refine(ground(cr(x,64.),50)[1],T); w=bogoliubov(z,T,2e-4)[0]/2e-4; print('magnetized',x,w[1:3].round(4))
    g=cr(13.5,64.); T=coupling(g); d=.15*1.025/9; th=np.arange(0,91,7.5); C=np.array([np.sort(sounds(STATES['hexagon'],T,(d,(np.sin(np.radians(t)),0,np.cos(np.radians(t)))))[0].real) for t in th])
    V0=V(STATES['hexagon'],T)**.5; rest=np.array([sorted(c,key=lambda t:-abs(t-V0))[:3] for c in C]); rest.sort(axis=1)
    for i in range(3): print('angle',i,path(zip(th,rest[:,i])))
    K=np.linspace(0,1.2,25); k,a,b,c=params(g); e=K**2/2
    L=dict(density=np.sqrt(e*(e+2*hexs(g)[2]**2)),axial=np.sqrt(e*(e+2*hexs(g)[1]**2)),transverse=np.sqrt(e*(e+2*hexs(g)[0]**2)),gapdouble=np.sqrt((e-2*a)*(e-2.5*b)),gapsingle=np.sqrt((e-2*a-5*b/12)*(e-15*b/4)))
    for n in L: print(n,path(zip(K,L[n])))
    from field import low,saturation
    T=coupling(cr(13.5,64.)); ps=saturation(*params(cr(13.5,64.))[1:]); C=[(0.,0.)]
    for p in np.r_[np.arange(.01,.1301,.01),.135,.14,.145,.15,.155]: C.append((p,np.linalg.norm(spin(low(T,p)[1]))))
    print('magnetization',path(C+[(ps,3.)]))
    from math import comb
    from neighbor import nb
    z=nb(.21); co=[z[3-m]*np.sqrt(comb(6,3+m)) for m in range(3,-4,-1)]; r=np.roots(np.trim_zeros(co,'f')); print('roots of the neighbor',r.round(4),'plus one at infinity and one at 0?')
