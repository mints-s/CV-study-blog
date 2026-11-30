"""원형 U-Net의 크기와 자체 손실 예제를 검산한다."""
import math
n=572; enc=[]
for i in range(4):
 n-=4; enc.append(n); assert n%2==0; n//=2
n-=4
assert enc==[568,280,136,64] and n==28
crops=[]; dec=[]
for e in reversed(enc):
 n*=2; crops.append((e-n)//2); assert (e-n)%2==0
 n-=4; dec.append(n)
assert dec==[52,100,196,388] and crops==[4,16,40,88]
assert (572-n)//2==92
for d in [2,20]:
 w=1+10*math.exp(-d*d/50)
 print('distance sum, weight, loss:',d,w,-w*math.log(.8))
w=1+10*math.exp(-4/50)
a=math.log(4)
def loss(a): return w*math.log1p(math.exp(-a))
h=1e-6; fd=(loss(a+h)-loss(a-h))/(2*h); grad=w*(.8-1)
assert abs(fd-grad)<1e-8
print('gradient analytic/numerical:',grad,fd)
print('encoder:',enc,'decoder:',dec,'crop:',crops,'PASS')
