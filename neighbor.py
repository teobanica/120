"""The phase next to the hexagon: z=p|2>+iq|0>+p|-2>, p^2=(1-eta)/4, q^2=(1+eta)/2. Its energy and sound speeds, and where it ends."""
from spinor import *
from ground import cr,ground
def nb(eta):
    z=np.zeros(7,complex); z[1]=z[5]=np.sqrt((1-eta)/4); z[3]=1j*np.sqrt((1+eta)/2); return z
def params(g):
    a=((g[0]-g[6])+21/11*(g[6]-g[4]))/7; b=((g[2]-g[6])+18/11*(g[6]-g[4]))/7; c=(g[6]-g[4])/11; c0=g[6]-9/11*(g[6]-g[4]); return c0,a,b,c   # V=c0+7a w0+7b w2+c S^2
def table(a0,a4):
    g=cr(a0,a4); T=coupling(g); c0,a,b,c=params(g); eta=b/(4*b-3*a); z=nb(eta); r=np.einsum('abcd,b,c,d->a',T,z.conj(),z,z)-V(z,T)*z
    s,h=sounds(z,T); return eta,np.linalg.norm(r),V(z,T),c0+25*b/12+a*eta/4,s,h,(a,b,c)
def formulas(a,b,c):
    """squares of the axial and transverse speeds of spin waves, contact forces. With dipoles the smallest values, over the directions, are given by c -> c-d"""
    eta=b/(4*b-3*a); return a*eta+2*c*(1-eta),(5+eta)*(c-2*a*b/3/(a+b))
def ends(a4,d=0.):
    """values of a_0: transition from the hexagon, crossing of the 2 spin speeds, end of the phase"""
    _,_,b,c=params(cr(0.,a4)); aH=(21*a4-1025)/11; c-=d; return aH,aH+700*b*c/(b-c),aH+700*3*b*c/(2*b-3*c)
if __name__=='__main__':
    print('a_0, a_4, residual of the equation, energy minus formula, squares of the speeds, formulas, energy of the best state found minus energy')
    for a0,a4 in ((29.01,64.),(30.,64.),(40.,64.),(48.,64.),(49.5,64.),(24.5,60.)):
        eta,r,v,v2,s,h,(a,b,c)=table(a0,a4); print(a0,a4,'%.0e %.0e'%(r,v-v2),(s.real**2).round(6),np.round([v]+list(formulas(a,b,c)),6),'%.0e'%(ground(cr(a0,a4),30)[0]-v))
    r=np.random.default_rng(1)
    for _ in range(5):
        b,c=-r.uniform(.02,.2),r.uniform(.01,.1); a=r.uniform(0,1)*3*b*c/(2*b-3*c); g6=.8+9*c; g={6:g6,4:g6-11*c,2:g6+7*b-18*c,0:g6+7*a-21*c}; z=nb(b/(4*b-3*a)); s,h=sounds(z,coupling(g)); x,t=formulas(a,b,c)
        assert abs(np.sort(s.real**2)-np.sort([x,t,t,V(z,coupling(g))])).max()<1e-9
    print('random couplings: the formulas hold')
    for a4 in (64.,60.,56.): print('a4',a4,'transition, crossing, end',np.round(ends(a4),3),'end with dipoles',round(ends(a4,.15*1.025/9)[2],3))
