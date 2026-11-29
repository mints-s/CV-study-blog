"""Day 15의 자체 수치 예제를 검산한다. 학습 실험은 아니다."""
from math import isclose

W = ((0.1, 0.2), (0.0, -0.5))
x = [2.0, -1.0]
t = [1.0, 1.0]
def forward(x, w=W):
    f = [sum(a*b for a,b in zip(row,x)) for row in w]
    y = [a+b for a,b in zip(x,f)]
    return f, y, [max(0.0,a) for a in y]
def loss(x):
    z = forward(x)[2]
    return sum((a-b)**2 for a,b in zip(z,t))/2
f,y,z = forward(x)
assert f == [0.0,0.5] and y == [2.0,-0.5] and z == [2.0,0.0]
assert loss(x) == 1.0
mask = [float(a>0) for a in y]
J = [[mask[i]*(float(i==j)+W[i][j]) for j in range(2)] for i in range(2)]
grad = [sum(J[i][j]*(z[i]-t[i]) for i in range(2)) for j in range(2)]
h = 1e-6
fd = []
for j in range(2):
    xp=x.copy(); xm=x.copy(); xp[j]+=h; xm[j]-=h
    fd.append((loss(xp)-loss(xm))/(2*h))
assert max(abs(a-b) for a,b in zip(grad,fd)) < 1e-8
assert forward(x,((0,0),(0,0)))[2] == [2.0,0.0]
assert isclose(28.54-25.03,3.51)
assert round((28.54-25.03)/28.54*100,2) == 12.30
assert round((27.2-21.2)/21.2*100,2) == 28.30
assert isclose(25.03-24.52,0.51)
print('forward:',f,y,z,'loss:',loss(x))
print('Jacobian:',J,'gradient:',grad,'finite difference:',fd)
print('PASS: ReLU, gradient, percentage points and relative changes')
