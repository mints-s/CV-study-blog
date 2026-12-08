"""SIFT 설명의 scale·곡률·거리 비율·정규화를 검산한다."""
from math import isclose,sqrt
k=2**(1/3)
assert isclose(k**3,2) and isclose(1.6*k**3,3.2)
assert 8+9+9==26 and 4*4*8==128
score=lambda a,b:(a+b)**2/(a*b)
assert isclose(score(4,1),6.25) and score(4,1)<12.1
assert isclose(score(20,1),22.05) and score(20,1)>12.1
for a,b in [(.30,.50),(.45,.50),(.42,.50)]:
 assert (a/b<.8)==(a*a<.64*b*b)
 print('distances',a,b,'ratio',a/b,'squared ratio',(a/b)**2)
assert (.42/.5)**2<.8 and not (.42/.5<.8)
v=[3.,4.]+[0.]*126
norm=lambda v:[x/sqrt(sum(y*y for y in v)) for x in v]
u=norm(v);c=[min(x,.2) for x in u];out=norm(c)
assert isclose(sum(x*x for x in out),1) and out[0]>.2
print('scale factor',k,'edge scores',score(4,1),score(20,1))
print('After clipping and renormalizing:',out[:2])
print('All numeric checks passed; no SIFT benchmark executed.')
