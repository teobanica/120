"""The identity w_2|z|^2=(7/5)|u|^2+(84/25)|v|^2 for spin 3, and the bound for all spins s>=3.
1. The recoupling coefficients used in the proof. 2. An independent proof in exact arithmetic: the 2 sides are invariant polynomials of bidegree
(3,3) with real coefficients, these form a space of dimension 9, and the 2 sides agree at rational points where the evaluations have rank 9."""
from exact import *
from sympy import Rational as Q, simplify
from sympy.physics.wigner import wigner_6j, clebsch_gordan
from collections import Counter
c=[5*wigner_6j(2,3,2,2,3,j) for j in range(1,6)]; print('recoupling coefficients of the spin 2 part',c); assert c==[Q(-1,7),Q(5,14),Q(-1,2),Q(5,14),Q(5,14)]
n=Counter(a+b+d for a,b,d in itertools.combinations_with_replacement(range(-3,4),3)); mu={j:n[j]-n[j+1] for j in range(10) if n[j]>n[j+1]}
print('spins in the symmetric cube, with multiplicities',mu); assert 2 not in mu
dim=sum(v*(v+1)//2 for v in mu.values()); print('dimension of the invariants with real coefficients',dim)
rg=random.Random(11); rows=[]
for _ in range(24):
    n0,w2,G=data(rnd(rg)); f1=norm2(3,3,2)*norm2(2,3,1)*G['m',1][JS[1].index(2)][JS[1].index(2)]; f3=norm2(3,3,2)*norm2(2,3,3)*G['m',3][JS[3].index(2)][JS[3].index(2)]
    assert w2*n0==Fr(7,5)*f1+Fr(12,5)*f3          # |v|^2=(5/7)f3, and (12/5)f3=(84/25)|v|^2
    rows.append([G['p',j][a][b] for j in JS for a in range(len(JS[j])) for b in range(a,len(JS[j]))])
rk=len(rref(rows)[0]); print('rank of the evaluations',rk,', identity true at all the points'); assert rk==dim
for s in range(3,13): assert simplify(clebsch_gordan(s,s,2,s,-s,0)**2-Q(5*s*(2*s-1),(s+1)*(2*s+1)*(2*s+3)))==0
print('weight of the regular polygon with 2s vertices checked for s=3,...,12')
