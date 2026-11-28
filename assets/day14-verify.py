"""좌표 변환, 단일 파라미터 최적화, 스케일 모호성의 합성 검산이다."""
import math
P=(1.,.5,4.)
K=(800.,600.,320.,240.)
def project(p,k):
    x,y,z=p;fx,fy,cx,cy=k
    return fx*x/z+cx,fy*y/z+cy
uv=project(P,K); assert uv==(520.,315.)
uv2=(.5*(uv[0]-100),.5*(uv[1]-40))
K2=(400.,300.,110.,100.)
assert project(P,K2)==uv2==(210.,137.5)
q=lambda p,k:((p[0]-k[2])/k[0],(p[1]-k[3])/k[1],1.)
assert q(uv,K)==q(uv2,K2)==(.25,.125,1.)
print('projection',uv,'crop+resize',uv2,'ray',q(uv,K))
loss=lambda f:.5*(f*.25+320-520)**2
f=760.;grad=(f*.25+320-520)*.25
fd=(loss(f+1e-4)-loss(f-1e-4))/2e-4
assert math.isclose(grad,fd,abs_tol=1e-8)
print('gradient',grad,'finite difference',fd)
for eta in (4.,40.):
    fnew=f-eta*grad
    print('eta',eta,'f',fnew,'u',fnew*.25+320,'loss',loss(fnew))
assert loss(770.)==28.125 and loss(860.)==112.5
scaled=tuple(3*x for x in P)
assert project(scaled,K)==uv
alpha=lambda sigma,delta:-math.expm1(-sigma*delta)
a=alpha(math.log(2),1.);b=alpha(math.log(2)/3,3.)
assert math.isclose(a,b) and a==.5
print('scale 3 projection',project(scaled,K),'alpha',b)
# 두 구간: 빨강과 초록, 각각 alpha 0.5, 검은 배경이다.
w=[a,(1-a)*a];T=(1-a)**2
assert w==[.5,.25] and sum(w)+T==1
print('weights',w,'background',T,'wrong normalized RGB', [x/sum(w) for x in w]+[0.])
