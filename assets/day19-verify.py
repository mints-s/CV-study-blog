"""CLIP의 교육용 대조 손실과 후보 집합 효과를 검산한다."""
from math import exp, log, isclose

def softmax(row):
    exps = [exp(x-max(row)) for x in row]
    return [v/sum(exps) for v in exps]

def loss(scores):
    b=len(scores)
    row=-sum(log(softmax(scores[i])[i]) for i in range(b))/b
    col=-sum(log(softmax([scores[j][i] for j in range(b)])[i]) for i in range(b))/b
    return (row+col)/2

assert isclose(loss([[2,0],[0,2]]),log(1+exp(-2)))
assert isclose(loss([[0,2],[2,0]]),log(1+exp(2)))
assert round(softmax([2,0])[0],6)==0.880797
assert round(softmax([2,0,-2])[0],6)==0.866813
assert round(loss([[2,0],[0,2]]),6)==0.126928
assert round(loss([[0,2],[2,0]]),6)==2.126928
assert 32768**2==1073741824
assert 32768**2*4/1024**3==4
print('loss:',loss([[2,0],[0,2]]))
print('mismatched pairs loss:',loss([[0,2],[2,0]]))
print('candidate scores:',softmax([2,0]),softmax([2,0,-2]))
print('All numeric checks passed; no model training or benchmark performed.')
