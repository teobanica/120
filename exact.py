"""Exact proof of w_2 <= 25/84 for all unit vectors of spin 3.
Identity: (25/84 |z|^2 |z|^2... ) i.e. (25/84)|z|^6 - w_2(z)|z|^2 = sum_j [ tr X_j M_j(z) + tr Y_j P_j(z) ], X_j,Y_j >=0 rational matrices,
M_j, P_j Gram matrices of the spin j parts of (zz)_F x Jz* and (zz)_F x z. Everything over the rationals."""
from fractions import Fraction as Fr
from math import factorial as f
import numpy as np, random, itertools, json, sys
def r3(a,p,b,q,j):
    """rational part of the Clebsch-Gordan coefficient <a p b q|j p+q>, without square roots"""
    s=Fr(0)
    for k in range(0,a+b-j+1):
        d=[k,a+b-j-k,a-p-k,b+q-k,j-b+p+k,j-a-q+k]
        if min(d)>=0:
            t=1
            for x in d: t*=f(x)
            s+=Fr((-1)**k,t)
    return s
def norm2(a,b,j): return Fr((2*j+1)*f(j+a-b)*f(j-a+b)*f(a+b-j),f(a+b+j+1))   # square of the constant
fac=lambda j,m:f(j+m)*f(j-m)
# complex rationals as pairs
def mul(a,b): return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
def add(a,b): return (a[0]+b[0],a[1]+b[1])
def sc(c,a): return (c*a[0],c*a[1])
R=[(m) for m in range(-3,4)]
T33={(F,p,q):r3(3,p,3,q,F) for F in (0,2,4,6) for p in R for q in R if abs(p+q)<=F}
TF={(F,K,q,j):r3(F,K,3,q,j) for F in (0,2,4,6) for K in range(-F,F+1) for q in R for j in range(abs(F-3),F+4) if abs(K+q)<=j}
def pair(y):
    out={}
    for F in (0,2,4,6):
        v={}
        for K in range(-F,F+1):
            s=(Fr(0),Fr(0))
            for p in R:
                q=K-p
                if abs(q)<=3: s=add(s,sc(T33[F,p,q],mul(y[p],y[q])))
            v[K]=s
        out[F]=v
    return out
JS={j:[F for F in (0,2,4,6) if abs(F-3)<=j<=F+3] for j in range(10)}
JS={j:v for j,v in JS.items() if v}
def data(y):
    """y_m with z_m = sqrt((3+m)!(3-m)!) y_m. returns |z|^2, w_2, Gram matrices (vectors divided by sqrt constants)"""
    n=sum(fac(3,m)*(y[m][0]**2+y[m][1]**2) for m in R); pr=pair({m:sc(fac(3,m),y[m]) for m in R})
    w2=norm2(3,3,2)*sum(fac(2,K)*(pr[2][K][0]**2+pr[2][K][1]**2) for K in range(-2,3))
    t={m:sc((-1)**(3-m),(y[-m][0],-y[-m][1])) for m in R}
    res={}
    for lab,u in (('m',t),('p',y)):
        for j,Fs in JS.items():
            vec=[]
            for F in Fs:
                v=[]
                for M in range(-j,j+1):
                    s=(Fr(0),Fr(0))
                    for q in R:
                        K=M-q
                        if abs(K)<=F: s=add(s,sc(TF[F,K,q,j]*fac(F,K)*fac(3,q),mul(pr[F][K],u[q])))
                    v.append(s)
                vec.append(v)
            G=[[sum(fac(j,M)*(a[M+j][0]*b[M+j][0]+a[M+j][1]*b[M+j][1]) for M in range(-j,j+1)) for b in vec] for a in vec]
            res[lab,j]=G
            if lab=='m': res['vec',j]=vec
    return n,w2,res
def rnd(rg): return {m:(Fr(rg.randint(-3,3)),Fr(rg.randint(-3,3))) for m in R}
rg=random.Random(5)
hexy={m:(Fr(int(abs(m)==3)),Fr(0)) for m in R}
def rref(A):
    A=[r[:] for r in A]; piv=[]; r=0
    for c in range(len(A[0])):
        p=next((i for i in range(r,len(A)) if A[i][c]!=0),None)
        if p is None: continue
        A[r],A[p]=A[p],A[r]; q=A[r][c]; A[r]=[x/q for x in A[r]]
        for i in range(len(A)):
            if i!=r and A[i][c]!=0: k=A[i][c]; A[i]=[x-k*y for x,y in zip(A[i],A[r])]
        piv.append(c); r+=1
        if r==len(A): break
    return A[:r],piv
def psd(X):
    """exact test X>=0 by elimination"""
    X=[r[:] for r in X]; n=len(X)
    for i in range(n):
        if X[i][i]<0: return False
        if X[i][i]==0:
            if any(X[i][k]!=0 for k in range(i,n)): return False
            continue
        for a in range(i+1,n):
            k=X[a][i]/X[i][i]
            for b in range(n): X[a][b]-=k*X[i][b]
    return True
KEYS=[(l,j) for l in 'mp' for j in JS]
if __name__=='__main__':
    n,w,G=data(hexy); print('hexagon',w/n**2)
    ker={}
    for k in KEYS:
        A,pv=rref(G[k]) if any(any(x!=0 for x in r) for r in G[k]) else ([],[]); ker[k]=A   # rows span the range of Gram at the hexagon, X must kill them
        print(k,len(G[k]),'rank at hexagon',len(A))
