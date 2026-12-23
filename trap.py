"""Trapped hexagon: exact reduction to scalar problems, and linear modes with dipoles in a sphere"""
from spinor import *
from scipy.linalg import eigh
aB=5.29177e-11; hb=1.054572e-34; amu=1.660539e-27; m=51.94*amu
def radial(gN,ratios,l=1,R=9.,n=1500):
    """GP in a spherical trap, hbar=m=omega=1, mu etc. u=r psi; gN=4 pi N a/a_ho. returns frequencies l=1, for lambda=ratio*2V"""
    h=R/(n+1); r=h*np.arange(1,n+1); K=np.diag(np.full(n,1/h**2))-np.diag(np.full(n-1,.5/h**2),1)-np.diag(np.full(n-1,.5/h**2),-1)
    u=r*np.exp(-r*r/8); u/=np.sqrt(h*(u@u)); 
    from scipy.linalg import solveh_banded
    mu=0; dt=.01
    rho=u*u/r**2/(4*np.pi)
    for it in range(20000):
        rho=u*u/r**2/(4*np.pi); d=1/h**2+r*r/2+gN*rho
        ab=np.zeros((2,n)); ab[0,1:]=-.5/h**2*dt; ab[1]=1+dt*d; un=solveh_banded(ab,u); nn=np.sqrt(h*(un@un)); un/=nn
        if np.abs(un-u).max()<1e-12: break
        u=un
    rho=u*u/r**2/(4*np.pi); H=K+np.diag(r*r/2+gN*rho); mu=u@H@u/(u@u); res=np.linalg.norm(H@u-mu*u)
    out=[]
    L0=H-mu*np.eye(n)+np.diag(l*(l+1)/(2*r*r)); w,v=np.linalg.eigh(L0); s=v*np.sqrt(np.clip(w,0,None))@v.T
    for q in ratios:
        e=np.linalg.eigvalsh(s@(L0+np.diag(2*q*gN*rho))@s); out.append(np.sqrt(e[0]))
    return mu,out,res
if __name__=='__main__':
    for a4 in (64.,56.):
        g={0:13.5,2:-7.,4:a4,6:102.5}; ahex=V(STATES['hexagon'],coupling(g)); lx=-2/7*13.5+3/11*a4+102.5/77; lz=102.5*2-2*ahex; d=.15*102.5/9; rat=[1,lz/2/ahex,lx/2/ahex,(lx/2-1.5*d)/ahex]; print('a_hex',ahex,'ratios',rat,'sqrt',np.sqrt(rat))
        for N in (1e3,2e4,1e5):
            aho=np.sqrt(hb/(m*2*np.pi*413)); gN=4*np.pi*N*ahex*aB/aho; print(N,'aho',aho,'(mu,[density,axial,transverse,azimuthal with dipoles],res)',radial(gN,rat,R=max(8,2.2*(15*N*ahex*aB/aho)**.2)))
    # dipoles in a sphere, linear modes: A=Lambda/2+d N^(1/2)(3P-1)N^(1/2) on 3x3 tensors, P=trace part 1, symmetric traceless 2/5, antisymmetric 0
    g={0:.135,2:-.07,4:.64,6:1.025}; d=.15/9*1.025; T=coupling(g); Vh=V(STATES['hexagon'],T)
    Lam=np.array([-2/7*.135+3/11*.64+1.025/77]*2+[2*1.025-2*Vh]); N=np.diag(np.sqrt([1.5,1.5,9]))
    def P(M): t=np.trace(M)/3*np.eye(3); s=(M+M.T)/2-t; return t+.4*s
    A=np.zeros((9,9))
    for j in range(9):
        M=np.zeros(9); M[j]=1; M=M.reshape(3,3); A[:,j]=(np.diag(Lam/2)@M+d*N@(3*P(N@M)-N@M)).ravel()
    w,v=np.linalg.eigh((A+A.T)/2); print('asym',abs(A-A.T).max(),'omega/omega0 with dipoles',np.sqrt(w/Vh)); print('without',np.sqrt(np.sort(np.repeat(Lam/2/Vh,3))))
    # plane wave speeds
    z=STATES['hexagon']
    for th in (0,30,45,60,90):
        k=[np.sin(np.radians(th)),0,np.cos(np.radians(th))]; print('k angle',th,sounds(z,T,(d,k))[0].real)
    for n in (1e20,3.5e20): 
        u=hb/m*np.sqrt(4*np.pi*100*aB*n); print('n',n,'speed unit mm/s',u*1e3,'speeds',u*1e3*np.array([.27321,.68959,.74126,np.sqrt(1.025)]),'B_c mG along axis',m*(u**2)*.68959**2/3/(2*9.274e-24)*1e7)
    # thermal estimate: variance of a rotation angle about a transverse axis, linear waves only, m T^2/(12 hbar^3 n N c)
    n=3.5e20; c=.27321*hb/m*np.sqrt(4*np.pi*100*aB*n); kT=1.380649e-23*100e-9; print('m c^2/k_B for the 3 sounds, nK',[round(m*(x*hb/m)**2*4*np.pi*100*aB*n/1.380649e-23*1e9,1) for x in (.27321,.68959,.74126)])
    print('rms angle at 100 nK, radians',np.sqrt(m*kT**2/(12*hb**3*n*1.5*c)),' field of the saturation in mG',.1603571*m*4*np.pi*100*aB*n*(hb/m)**2/(2*9.274e-24)*1e7)
    for n in (1e20,3.5e20):
        unit=m*(hb/m)**2*4*np.pi*100*aB*n/(2*np.pi*hb); al,be=-.022142857,-.066428571
        print('density',n,'unit of frequency, Hz %.0f'%unit,' double gap %.0f'%(unit*np.sqrt(5*al*be)),' simple gap %.0f'%(unit*np.sqrt(7.5*be*(al+5*be/24))))
