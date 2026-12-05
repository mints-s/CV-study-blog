"""투영·픽셀 alpha·순서 합성을 검산한다. 학습 benchmark는 실행하지 않는다."""
from math import exp, isclose

def mm(a, b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
def transpose(a):
    return list(map(list,zip(*a)))
def project(p):
    x,y,z=p
    return [100*x/z,100*y/z]
def jacobian(p):
    x,y,z=p
    return [[100/z,0,-100*x/z**2],[0,100/z,-100*y/z**2]]

# 광축 밖 위치에서도 해석 Jacobian을 유한차분으로 확인한다.
for p in [[0.,0.,2.],[.3,-.2,2.]]:
    j=jacobian(p);eps=1e-6
    for k in range(3):
        plus=p.copy();minus=p.copy();plus[k]+=eps;minus[k]-=eps
        fd=[(a-b)/(2*eps) for a,b in zip(project(plus),project(minus))]
        assert all(isclose(fd[r],j[r][k],abs_tol=1e-7) for r in range(2))
j=jacobian([0,0,2]);cov=[[.01,0,0],[0,.04,0],[0,0,.09]]
screen=mm(mm(j,cov),transpose(j))
assert screen==[[25.,0.],[0.,100.]]
a=.8*exp(-.5*25/25)
a_lowpass=.8*exp(-.5*25/25.3)
assert isclose(a,.4852245277701068)
assert abs(a_lowpass-.488110)<1e-6

def blend(items):
    rgb=[0.,0.,0.];t=1.;weights=[]
    for alpha,color in items:
        w=t*alpha;weights.append(w)
        rgb=[v+w*c for v,c in zip(rgb,color)];t*=1-alpha
    assert isclose(sum(weights)+t,1)
    return rgb,t
red=(.5,(1,0,0));blue=(.25,(0,0,1))
a_rgb,a_t=blend([red,blue]);b_rgb,b_t=blend([blue,red])
assert a_rgb==[.5,0,.125] and b_rgb==[.375,0,.25]
assert a_t==b_t==.375
assert isclose(2/1.6**3,.48828125)
print('Projection covariance:',screen)
print('Alpha ideal / low-pass only:',a,a_lowpass)
print('Red then blue:',a_rgb,'Blue then red:',b_rgb)
print('Jacobian, projection, blending and split-volume checks passed.')
