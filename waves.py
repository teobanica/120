"""Independent check: time evolution of the 7 component Gross-Pitaevskii equation on a ring, with dipoles. No linearization is used."""
from spinor import *
T=coupling({0:.135,2:-.07,4:.64,6:1.025}); d=.15/9*1.025
ops=np.array(S)
def step(psi,ref,dt,Q,dip):
    h=np.einsum('abcd,xb,xd->xac',T,ref.conj(),ref)
    if dip:
        sp=np.einsum('xa,iab,xb->xi',ref.conj(),ops,ref).real; sp=sp-sp.mean(0); h=h+np.einsum('xi,iab->xab',d*sp@Q,ops)
    w,v=np.linalg.eigh(h); return np.einsum('xab,xb,xcb,xc->xa',v,np.exp(-1j*dt*w),v.conj(),psi)
def run(axis,k,kdir,dip,eps=1e-3,steps=6000,dt=None,n=16):
    L=2*np.pi/k; x=np.arange(n)*L/n; z=STATES['hexagon']; from scipy.linalg import expm
    kd=np.array(kdir,float); kd/=np.linalg.norm(kd); Q=3*np.outer(kd,kd)-np.eye(3)
    G=np.eye(7) if axis is None else S[axis]
    psi=np.array([expm(1j*eps*np.cos(k*xx)*G)@z for xx in x]); q=np.fft.fftfreq(n,1/n)*k; dt=dt or .02; Half=np.exp(-1j*dt*q**2/4)[:,None]
    y=G@z; rec=[]
    for s in range(steps):
        psi=np.fft.ifft(Half*np.fft.fft(psi,axis=0),axis=0)
        mid=step(psi,psi,dt/2,Q,dip); mid=step(psi,mid,dt/2,Q,dip); psi=step(psi,mid,dt,Q,dip)
        psi=np.fft.ifft(Half*np.fft.fft(psi,axis=0),axis=0)
        ph=np.einsum('a,xa->x',z.conj(),psi).mean(); a=(psi*np.conj(ph/abs(ph)))@y.conj(); rec.append((a.imag*np.cos(k*x)).mean())
    rec=np.array(rec); t=dt*np.arange(1,steps+1)
    from scipy.optimize import curve_fit
    f0=np.fft.rfftfreq(steps*8,dt)*2*np.pi; w0=f0[np.argmax(np.abs(np.fft.rfft((rec-rec.mean())*np.hanning(steps),steps*8)))]
    p,_=curve_fit(lambda t,A,w,B:A*np.cos(w*t)+B*np.sin(w*t),t,rec,p0=[rec[0],w0,0]); return abs(p[1])
if __name__=='__main__':
    for k,dt in ((.05,.05),(.1,.05),(.1,.025)):
        for name,axis in (('phase',None),('rotation x',0),('rotation y',1),('rotation z',2)):
            for dip,kd in ((0,(0,0,1)),(1,(0,0,1)),(1,(1,0,0))):
                w=run(axis,k,kd,dip,steps=int(600*(.05/k)/dt),dt=dt); c=np.sqrt(w*w/k/k-k*k/4); f=sounds(STATES['hexagon'],T,(d*dip,kd))[0].real; print('k',k,'step',dt,name,'dipoles',dip,'k along',kd,'speed %.5f'%c,'distance to the formulas %.1e'%abs(f-c).min())
