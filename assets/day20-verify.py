"""두 유한 구간의 렌더링과 NeRF 조회 수를 검산한다. 모델 학습은 실행하지 않는다."""
from math import exp, log, isclose

def render(sigmas,deltas,colors,bg):
    trans=1.;out=[0.,0.,0.];weights=[]
    for sigma,delta,color in zip(sigmas,deltas,colors):
        alpha=1-exp(-sigma*delta);w=trans*alpha;weights.append(w)
        out=[v+w*c for v,c in zip(out,color)];trans*=1-alpha
    return [v+trans*c for v,c in zip(out,bg)],weights,trans
s=[log(2),log(4)];c=[(1,0,0),(0,0,1)]
black,w,t=render(s,[1,1],c,(0,0,0));white,_,_=render(s,[1,1],c,(1,1,1))
assert all(isclose(x,y) for x,y in zip(black,[.5,0,.375]))
assert all(isclose(x,y) for x,y in zip(white,[.625,.125,.5]))
assert isclose(sum(w)+t,1)
scaled,_,_=render([v/2 for v in s],[2,2],c,(1,1,1))
assert all(isclose(x,y) for x,y in zip(scaled,white))
assert 64+(64+128)==256
assert 800*800*256==163840000
assert (3*2*10,3*2*4)==(60,24)
assert (3+3*2*10,3+3*2*4)==(63,27)
print('weights:',w,'remaining:',t,'black:',black,'white:',white)
print('Scale invariance, sample counts, encoding dimensions: passed.')
