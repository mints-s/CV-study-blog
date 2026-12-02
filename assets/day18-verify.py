"""Day 18의 패치 투영과 크기·정확도 차이를 검산한다. 모델 학습은 수행하지 않는다."""
from math import isclose

image = [[4 * r + c + 1 for c in range(4)] for r in range(4)]
weights = [(1, 0), (0, 1), (1, 0), (0, 1)]
patches = [[image[r+i][c+j] for i in range(2) for j in range(2)]
           for r in (0, 2) for c in (0, 2)]
projected = [tuple(sum(p[k]*weights[k][d] for k in range(4))
                   for d in range(2)) for p in patches]
# 학습 프레임워크의 cross-correlation 규약으로 같은 kernel을 적용한다.
kernel = [[[weights[2*i+j][d] for d in range(2)] for j in range(2)]
          for i in range(2)]
conv = [tuple(sum(image[r+i][c+j]*kernel[i][j][d]
                  for i in range(2) for j in range(2)) for d in range(2))
        for r in (0, 2) for c in (0, 2)]
assert projected == conv == [(6, 8), (10, 12), (22, 24), (26, 28)]
print('patch projections:', projected)
s224 = (224//16)**2 + 1
s384 = (384//16)**2 + 1
assert (s224, s384) == (197, 577)
assert (s224*s224, s384*s384) == (38809, 332929)
assert (12*s224*s224, 12*s384*s384) == (465708, 3995148)
assert round((s384/s224)**2, 2) == 8.58
print('pixel ratio:', (384/224)**2)
print('attention score ratio:', (s384/s224)**2)
for base, large, expected in [(77.91,76.53,-1.38),(83.97,85.15,1.18),(84.15,87.12,2.97)]:
    assert isclose(large-base, expected, abs_tol=1e-12)
    print('Large minus Base (percentage points):', round(large-base,2))
assert isclose((0.64206-0.61382)*100, 2.824, abs_tol=1e-12)
print('All arithmetic checks passed.')
