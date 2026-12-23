"""Linear spin modes of the trapped hexagon with dipoles, in the hydrodynamic limit, for a harmonic trap with 3 frequencies.
The field of a magnetization m x inside the ellipsoid comes from the potential P of tau=1-sum x_i^2/A_i^2, with -Laplace(P)=tau inside:
P=(A_1A_2A_3/8) int_0^inf (1-sum x_i^2/(A_i^2+t))^2 dt/sqrt(prod(A_i^2+t)), and field_a=sum_bi m_bi (A_i^2/2) d_a d_b d_i P."""
import numpy as np
from scipy.integrate import quad
def field_operator(freq):
    A=np.mean(freq)/np.array(freq,float); B=A*A; I=np.zeros((3,3))
    for i in range(3):
        for j in range(3): I[i,j]=quad(lambda t:1/((B[i]+t)*(B[j]+t)*np.sqrt(np.prod(B+t))),0,np.inf,epsabs=1e-13,epsrel=1e-13)[0]
    I*=np.prod(A)/8
    # quartic part of P is sum_ij I_ij x_i^2 x_j^2 ; its third derivatives d_a d_b d_i are linear, coefficient of x_l below
    e=np.eye(3); d4=np.zeros((3,3,3,3))
    for a,b,i,l in np.ndindex(3,3,3,3): d4[a,b,i,l]=8*(I[a,i]*e[a,b]*e[i,l]+I[a,b]*e[a,i]*e[b,l]+I[a,b]*e[a,l]*e[b,i])
    return np.einsum('abil,i->albi',d4,B/2).reshape(9,9)          # (a,l)<-(b,i)
def modes(freq,axis=2,a=(13.5,-7.,64.,102.5),ratio=.15):
    g0,g2,g4,g6=a; ga=(g6-g4)/11; al=(g0-g6)/7+3*ga; be=(g2-g6)/7+18*ga/7; g=g6-9*ga+al+25*be/12; d=ratio*g6/9
    c2=np.full(3,1.5*ga-al); N=np.full(3,1.5); c2[axis]=g6-g; N[axis]=9.
    P=field_operator(freq); n=np.repeat(np.sqrt(N),3); f=np.array(freq,float)
    op=np.diag(np.repeat(c2,3))+d*n[:,None]*(3*P-np.eye(9))*n; op=np.tile(f**2,3)[:,None]*op/g
    w=np.linalg.eigvals(op); assert abs(w.imag).max()<1e-8*abs(w).max(); return np.sort(np.sqrt(w.real))
if __name__=='__main__':
    P=field_operator((1,1,1)); print('sphere: eigenvalues of the field operator',np.sort(np.linalg.eigvals(P).real).round(6)); print('sphere, frequencies',modes((1,1,1)).round(4))
    for ax in range(3): print('trap 320,400,550 Hz, axis of the hexagon along direction',ax+1,modes((320,400,550),ax).round(1))
