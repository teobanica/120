"""Exact proof of the magnetic inequality (35/12)w_0-2w_2+(55/18)w_4>=0 for spin 3, by an identity with 5 squares.
Notation: U(j,F)=((zz)_F x z^t)_j and T(j,F)=((zz)_F x z)_j. We expand both sides in the monomials in y and conj(y), where
z_m=sqrt((3+m)!(3-m)!) y_m, and compare all the coefficients. Only integers and fractions are used."""
from exact import *
from math import isqrt
from collections import defaultdict
def times(p,q):
    out=defaultdict(Fr)
    for (a,b),x in p.items():
        for (c,d),y in q.items(): out[tuple(sorted(a+c)),tuple(sorted(b+d))]+=x*y
    return out
def bar(p): return {(b,a):x for (a,b),x in p.items()}
def accumulate(total,c,p,q):
    for k,x in times(p,bar(q)).items(): total[k]+=c*x
def pairs(F):
    """components of (zz)_F, divided by sqrt(norm2(3,3,F)*fac(F,K))"""
    out={K:defaultdict(Fr) for K in range(-F,F+1)}
    for a in R:
        for b in R:
            if abs(a+b)<=F: out[a+b][tuple(sorted((a,b))),()]+=fac(3,a)*fac(3,b)*r3(3,a,3,b,F)
    return out
P={F:pairs(F) for F in (0,2,4,6)}
def triple(kind,j,F):
    """components of U(j,F) or T(j,F), divided by sqrt(norm2(3,3,F)*norm2(F,3,j)*fac(j,M))"""
    out={M:defaultdict(Fr) for M in range(-j,j+1)}
    for K in range(-F,F+1):
        for q in R:
            if abs(K+q)<=j:
                last={((),(-q,)):Fr((-1)**(3-q))} if kind=='U' else {((q,),()):Fr(1)}
                for k,x in times(P[F][K],last).items(): out[K+q][k]+=x*fac(F,K)*fac(3,q)*r3(F,K,3,q,j)
    return out
def root(x):
    r=Fr(isqrt(x.numerator),isqrt(x.denominator)); assert r*r==x; return r
# each square is a sum over F of sign*sqrt(coefficient)*U or T
SQUARES=[('U',1,{2:(1,Fr(49,6))}),('T',1,{2:(1,Fr(49,30))}),('U',2,{2:(1,Fr(4,15)),4:(-1,Fr(55,9))}),
 ('U',3,{0:(1,Fr(35,72)),2:(-1,Fr(8,7)),4:(1,Fr(605,126))}),('T',3,{0:(1,Fr(175,72)),2:(-1,Fr(14,5))})]
def clean(p): return {k:x for k,x in p.items() if x}
if __name__=='__main__':
    low=defaultdict(Fr)
    for F,c in ((0,Fr(35,12)),(2,Fr(-2)),(4,Fr(55,18))):
        for K in P[F]: accumulate(low,c*norm2(3,3,F)*fac(F,K),P[F][K],P[F][K])
    left=clean(times(low,{((m,),(m,)):Fr(fac(3,m)) for m in R})); right=defaultdict(Fr)
    for kind,j,terms in SQUARES:
        comp={F:triple(kind,j,F) for F in terms}
        for F,(s,c) in terms.items():
            for G,(t,e) in terms.items():
                w=s*t*root(c*e*norm2(3,3,F)*norm2(F,3,j)*norm2(3,3,G)*norm2(G,3,j))
                for M in range(-j,j+1): accumulate(right,w*fac(j,M),comp[F][M],comp[G][M])
    right=clean(right); print('monomials',len(left),len(right),'the 2 sides are equal:',left==right); assert left==right
