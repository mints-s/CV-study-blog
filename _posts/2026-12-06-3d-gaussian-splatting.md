---
layout: post
title: "3D Gaussian Splatting: 공간을 타원체로 학습하고 화면에 합성한다"
description: "이방성 Gaussian·적응적 증식·타일 렌더러를 연결하고, 투영과 가림 합성의 수치 예제로 속도·품질·메모리의 교환관계를 읽는다."
date: 2026-12-06 05:00:00 +09:00
category_label: 논문 리뷰
series_day: 21
topic: "3D GAUSSIAN SPLATTING"
cover: /assets/day21-gaussian-splatting.svg
tags: [3dgs, gaussian-splatting, rendering, reconstruction]
reading_time: 12
---

**논문:** *3D Gaussian Splatting for Real-Time Radiance Field Rendering* · Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis · ACM TOG 42(4), SIGGRAPH 2023이다. 읽은 버전은 **arXiv:2308.04079v1, 2023-08-08, 부록 포함 14쪽**이다. 아래 그림·표·쪽 번호는 이 PDF 기준이다. [원문](https://arxiv.org/pdf/2308.04079v1) · [저자 프로젝트](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [공식 코드](https://github.com/graphdeco-inria/gaussian-splatting)

> **1분 요약**
>
> 3DGS는 장면을 위치·크기·방향·불투명도·색을 가진 3차원 Gaussian들의 집합으로 표현한다. 각 Gaussian을 화면의 타원으로 투영한 뒤, 앞에서 뒤 순서로 색을 합성한다. 영상 오차로 속성을 학습하면서 필요한 Gaussian을 복제·분할하고 불필요한 것은 제거한다. 핵심 기여는 **표현, 개수 조절, 빠른 미분 가능 렌더러를 함께 설계한 것**이다. 원문은 높은 렌더링 속도를 보고하지만, 장면별 학습과 수백 MB의 표현 저장량이 필요하다. 빠른 새 시점 합성이 정확한 표면·물성 복원을 보장하지는 않는다.
>
> **기억할 문장:** 광선 위 공간을 반복 조회하는 대신, 학습된 공간 요소를 화면에 투영해 가림 순서대로 합성한다.

## 1. 전체 내용: NeRF의 질문에 다른 표현과 렌더러로 답한다

입력은 정적 장면의 여러 사진과 SfM으로 추정한 카메라·희소 점군이다. 각 점을 작은 3D Gaussian으로 초기화하고, 방향에 따라 변하는 색을 구면 조화 함수(SH)의 계수로 저장한다. 카메라가 정해지면 3D Gaussian을 2D 타원으로 투영한다. 타일별 깊이 순서로 타원을 합성해 예측 영상을 얻는다. 촬영 영상과의 손실을 역전파해 위치·공분산·opacity·SH 계수를 갱신한다. 학습 도중 Gaussian을 늘리거나 지우면서 부족한 세부 구조와 과도하게 큰 요소를 조정한다. 학습이 끝나면 같은 장면 표현을 새로운 카메라로 투영해 새 시점 영상을 렌더링한다. [1, §3–6]

**[해석]** [NeRF]({{ '/notes/nerf/' | relative_url }})와 목표는 같지만 계산 경로가 다르다. NeRF 원형은 광선 위 여러 점에서 MLP를 조회한다. 3DGS는 명시적으로 저장한 요소를 rasterization한다. 따라서 ‘NeRF를 점군으로 변환하는 후처리’가 아니라 **사진에서 장면 표현을 직접 최적화하는 별도 방법**이다. 초기 카메라와 점군이 필요한 이유는 [SfM·Bundle Adjustment]({{ '/notes/sfm-bundle-adjustment/' | relative_url }})와 연결된다.

## 2. 핵심 아이디어: 세 요소를 함께 바꾼다

| 구성 | 원문이 바꾼 것 | 의미와 대가 |
| --- | --- | --- |
| 이방성 3D Gaussian | 세 축의 크기와 회전을 학습한다. | 가늘거나 납작한 구조에 맞출 수 있다. 실제 표면 mesh는 아니다. |
| Adaptive density control | 위치 기울기와 크기를 보고 clone·split하고 낮은 opacity 등을 제거한다. | 고정된 초기 점군의 개수에 갇히지 않는다. 개수와 메모리는 학습 중 변한다. |
| 타일 기반 미분 가능 렌더러 | 타일·깊이로 정렬하고 앞에서 뒤로 합성한다. | GPU 병렬화와 역전파가 빠르다. 픽셀마다 정확한 교차 순서를 구하는 것은 아니다. |

**[원문]** 이 세 항목이 논문의 주요 기여다. **[해석]** Gaussian이라는 수학 함수의 사용 자체를 최초 기여로 읽지 않는다. 원문도 과거 point splatting·Gaussian 기반 표현을 인용하며, 복잡한 장면을 학습하고 빠르게 렌더링하는 결합을 강조한다.

## 3. 수식: 3차원 타원체가 픽셀의 α가 되기까지

### 위치·크기·방향을 분리한다

Gaussian i의 중심은 μᵢ∈ℝ³, 공분산은 Σᵢ∈ℝ³ˣ³이다. 중심에서의 상대 좌표를 명시하면 원문 식 (4)–(6)은 다음처럼 읽을 수 있다.

$$
G_i(\mathbf x)=\exp\left[-\tfrac12(\mathbf x-\boldsymbol\mu_i)^T
\Sigma_i^{-1}(\mathbf x-\boldsymbol\mu_i)\right],\qquad
\Sigma_i=R_i S_i S_i^T R_i^T
$$

Sᵢ=diag(sₓ,sᵧ,s_z)는 양수 축 크기이고, Rᵢ는 단위 quaternion으로부터 얻은 회전이다. 코드에서는 scale의 지수 변환과 quaternion 정규화를 사용한다. 이 구성으로 유효한 공분산을 유지하며, 양수 scale에서는 양의 정부호가 된다. Σ의 단위는 장면 길이의 제곱이다.

**[해석]** 이 Gaussian은 확률밀도의 정규화 상수를 붙인 PDF가 아니다. 중심에서 값이 1인 공간 가중 함수이며, 렌더링의 세기는 별도로 학습하는 opacity가 결정한다. ‘공분산을 줄이면 확률 총합을 유지하도록 중심 높이가 커진다’고 해석하면 안 된다.

### 원근 투영은 중심 주변에서 선형화한다

세계→카메라 회전을 R꜀, 카메라 좌표 중심을 (X,Y,Z), skew가 없는 초점거리를 fₓ,fᵧ라고 둔다. Z>0이고 왜곡을 보정한 pinhole 모델에서 2D 투영의 Jacobian은 다음과 같다.

$$
J=\begin{bmatrix}f_x/Z&0&-f_xX/Z^2\\0&f_y/Z&-f_yY/Z^2\end{bmatrix},\qquad
\Sigma_{2D}=J R_c\Sigma R_c^T J^T
$$

J∈ℝ²ˣ³의 단위는 pixel/장면 길이, Σ₂D∈ℝ²ˣ²의 단위는 pixel²이다. 카메라 이동은 중심 좌표와 그곳의 J에 반영된다. 이는 원문 식 (5)의 2D 부분을 차원을 분명히 해 다시 쓴 것이다. [1]

**[해석]** 원근 투영 전체를 정확한 Gaussian으로 바꾸는 식은 아니다. 중심에서의 국소 affine 근사이므로 카메라 가까이의 큰 Gaussian이나 깊이 방향으로 긴 요소에서는 근사가 거칠어질 수 있다.

### Opacity와 픽셀별 α를 구별한다

학습된 요소별 opacity를 oᵢ∈(0,1), 투영 중심을 mᵢ, 픽셀 좌표를 p라 두면 이상화한 픽셀별 가중치는 다음과 같다.

$$
g_i(\mathbf p)=\exp\left[-\tfrac12(\mathbf p-\mathbf m_i)^T
\Sigma_{2D,i}^{-1}(\mathbf p-\mathbf m_i)\right],\qquad
\alpha_i(\mathbf p)=o_i g_i(\mathbf p)
$$

정렬된 요소를 앞에서 뒤로 합성한다. cᵢ(d)∈ℝ³는 현재 카메라 방향에서 SH를 평가한 색이고 cᵦ는 배경색이다.

$$
T_i=\prod_{j<i}(1-\alpha_j),\qquad
C(\mathbf p)=\sum_i T_i\alpha_i\mathbf c_i(\mathbf d)
+\left[\prod_i(1-\alpha_i)\right]\mathbf c_b
$$

**[해석]** 합성식은 [volume rendering]({{ '/notes/ray-volume-rendering/' | relative_url }})과 같은 앞뒤 가림 구조다. 하지만 NeRF의 α=1−exp(−σδ)와 달리 여기서는 투영된 Gaussian과 opacity로 α를 만든다. o, α, NeRF의 밀도 σ를 같은 값으로 취급하지 않는다. SH도 물리적 재질·조명을 분리하는 모델이 아니라 시점 의존 색을 근사하는 표현이다.

<figure>
<img src="{{ '/assets/day21-gaussian-splatting.svg' | relative_url }}" alt="SfM 점에서 만든 3D Gaussian을 카메라로 투영하고 타일·깊이 정렬 후 앞에서 뒤로 합성한다. 영상 손실로 속성을 갱신하고 clone·split·prune한다. 아래 수치 예제의 2D 공분산은 대각 성분 25와 100 pixel 제곱이며 축 크기는 5와 10 pixel이다.">
<figcaption>그림 A. 원문 Figure 2·4와 식 (3)–(6)에 근거한 자체 도식이다. 아래 타원은 dᵀΣ₂D⁻¹d=1인 등고선이며 경계 밖의 기여가 0이라는 뜻은 아니다. 픽셀 크기를 보기 좋게 확대했다.</figcaption>
</figure>

## 4. 수치 예제: 투영 크기와 합성 순서를 검산한다

**[자체 계산]** 카메라 회전은 항등행렬, μ=(0,0,2), fₓ=fᵧ=100 pixel, 주점은 (0,0)으로 둔다. 3D 공분산은 diag(0.01,0.04,0.09)이고 길이는 임의의 장면 단위다. 중심에서 J의 첫 두 대각 성분은 50이므로 다음을 얻는다.

$$
\Sigma_{2D}=\operatorname{diag}(25,100)\;\mathrm{pixel}^2
$$

따라서 화면 축 크기는 √25=5 pixel, √100=10 pixel이다. 중심에서 (5,0)만큼 떨어진 픽셀은 g=exp(−1/2)≈0.606531이다. o=0.8이면 **α≈0.485225**다. opacity가 0.8이라고 모든 픽셀의 α가 0.8인 것은 아니다.

이 계산은 low-pass 보정을 생략한 이상화다. 확인한 CUDA 코드의 기본 보정은 Σ₂D의 대각에 **0.3 pixel²**를 더한다. 같은 점에서는 α≈0.488110이 된다. `antialiasing=True`의 추가 세기 보정은 이 두 번째 계산에도 포함하지 않았다. [2]

**[자체 계산]** 별도의 두 요소 예제에서 빨강의 α를 0.5, 파랑의 α를 0.25로 고정하고 검은 배경을 사용한다.

| 앞→뒤 순서 | 빨강 기여 | 파랑 기여 | 최종 RGB |
| --- | --- | --- | --- |
| 빨강→파랑 | 0.5 | (1−0.5)×0.25=0.125 | (0.5,0,0.125) |
| 파랑→빨강 | (1−0.25)×0.5=0.375 | 0.25 | (0.375,0,0.25) |

두 경우 모두 남은 투과율은 0.375지만 색은 다르다. **[해석]** 전체 불투명도가 같다고 색이 같은 것은 아니다. 순서가 바뀌면 앞 요소가 뒤 색을 가리는 방식이 달라진다. [검산 코드]({{ '/assets/day21-verify.py' | relative_url }})로 투영·Jacobian 유한차분·α·합성·split 크기를 확인했다. 모델 학습 성능을 재현한 결과는 아니다.

## 5. 학습과 렌더러: 개수를 늘리는 기준도 중요하다

**[원문 §5]** 영상 손실은 L=(1−λ)L₁+λL_D-SSIM이고 λ=0.2다. 속성은 Adam으로 최적화한다. 위치의 view-space gradient 크기가 큰 요소를 증식 후보로 삼고, 작은 요소는 clone, 큰 요소는 split한다. 낮은 opacity와 과도한 크기를 가진 요소를 제거하고 주기적으로 opacity를 낮춰 불필요한 요소의 제거를 돕는다. 여기서 ‘density control’은 **Gaussian 개수·공간 배치 조절**이며 NeRF의 σ를 직접 조절한다는 뜻은 아니다.

**[원문 §6·Appendix C]** 화면을 16×16 pixel 타일로 나누고, 각 Gaussian을 겹치는 타일마다 목록에 등록한다. 타일 ID와 깊이를 묶은 키를 radix sort해 타일별 목록을 만든다. 각 픽셀은 이 목록을 앞에서 뒤로 합성한다. 역전파는 정렬 목록을 반대로 순회하며 필요한 중간 투과율을 복구한다.

**[해석]** 타일마다 복제하는 것은 렌더링 목록의 참조다. 학습할 3D Gaussian 개수를 늘리는 clone과 다르다. 또한 중심 깊이 순서를 공유하므로 모든 픽셀에서 실제 공간 요소의 앞뒤 관계를 정확히 재계산하지 않는다. 이 근사가 빠른 속도의 한 조건이다.

<details markdown="1">
<summary>공식 구현과 원문을 구분해 확인한 부분</summary>

확인한 상위 저장소 커밋은 `54c035f7834b564019656c3e3fcc3646292f727d`, 연결된 rasterizer 커밋은 `9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0`이다. [2]

- `gaussian_model.py`는 exp로 scale, sigmoid로 opacity를 얻는다. `densify_and_clone`은 좌표를 그대로 복사한다. 원문 설명의 ‘위치 기울기 방향으로 이동’이 이 함수 안의 명시적 이동 연산으로 구현된 것은 아니다. 이후 최적화와 구분한다.
- `densify_and_split`의 기본 N=2이며 축 크기를 0.8N=1.6으로 나누고 부모를 지운다. 같은 등고선 타원체의 부피 합은 2/1.6³≈0.488281배다. 원문의 부피 보존이라는 직관적 설명을 정확한 기하 부피·질량 보존 법칙으로 읽지 않는다. Gaussian 간 겹침과 opacity도 별개다.
- `arguments/__init__.py`의 기본 증식 설정은 시작 500, 종료 15000, 간격 100 iteration이다. 실제 `train.py` 조건은 시작값보다 큰 iteration에 적용한다. SH degree는 0부터 시작해 1000 iteration마다 올려 최대 3, 즉 4개 band·RGB 각각 16개 계수를 사용한다.
- CUDA는 α를 최대 0.99로 제한하고 1/255보다 작으면 건너뛴다. 다음 투과율 T(1−α)가 0.0001보다 작아지면 **해당 요소를 합산하기 전에** 그 픽셀 처리를 멈춘다. 이상적인 모든 요소의 합과 코드의 절단 규약은 구분한다.
- README는 2024년 추가된 학습 가속·depth regularization·anti-aliasing·exposure compensation을 안내한다. 이 기능들을 2023년 원문의 기여나 Table 1의 설정으로 소급하지 않는다. 원문의 초기 해상도 warm-up 설명도 현재 `train.py`에 동일하게 구현되었다고 가정하지 않는다.

</details>

## 6. 핵심 Figure를 읽는 순서

| 위치 | 구성·읽는 순서 | 주장과 한계 |
| --- | --- | --- |
| Figure 2, p.5 | SfM 점→초기화→투영·rasterizer→영상, 검정 연산 흐름과 파랑 gradient 흐름을 구분한다. 수치 축은 없다. | 표현 최적화와 개수 조절이 함께 진행된다. 단일 사진의 feed-forward 복원 모델은 아니다. |
| Figure 3, p.5 | 렌더링·확대 영역·60% 축소해 보인 Gaussian을 비교한다. | 이방성이 세부 구조를 따라 배치됨을 보여준다. 축소된 가시화가 원래 렌더링 크기는 아니다. |
| Figure 4, p.6 | 위는 부족한 영역의 clone, 아래는 큰 요소의 split, 오른쪽은 최적화 지속이다. | 두 증식 경로의 역할을 구분한다. 실제 선택 조건은 gradient·크기이며 정답 표면을 직접 알고 선택하지 않는다. |
| Figure 10, p.11 | Ground Truth·Full·Isotropic의 같은 영역을 비교한다. 수치 축은 없다. | 이방성의 효과다. Ficus 예시는 두 설정 모두 최대 5k Gaussian으로 제한한 시각화 조건이다. |

<details markdown="1">
<summary>전체 Figure·Table 목록과 부록</summary>

| 항목 | 쪽 | 내용 |
| --- | --- | --- |
| Figure 1 | 1 | 품질·학습 시간·FPS를 붙인 대표 장면 비교 |
| Figure 2–3 | 5 | 전체 파이프라인·학습된 이방성 Gaussian |
| Figure 4 | 6 | Clone·split |
| Figure 5 | 7 | 실제 장면의 test-view 정성 비교 |
| Figure 6 | 8 | 7k와 30k 학습 비교 |
| Figure 7–9 | 10 | SfM 초기화·증식·gradient 대상 개수 제한 |
| Figure 10–12 | 11 | 이방성·관측 부족 영역의 실패 두 사례 |
| Table 1–2 | 8 | 실제 데이터셋 평균·Synthetic NeRF PSNR |
| Table 3 | 9 | 세 장면의 ablation |
| Table 4–6 | 14 | Mip-NeRF360 장면별 SSIM·PSNR·LPIPS |
| Table 7–9 | 14 | Tanks&Temples·Deep Blending 장면별 같은 세 지표 |

Appendix A(p.13)의 공분산·scale·quaternion 미분, B의 Algorithm 1 최적화·증식, C(p.13–14)의 타일 정렬·Algorithm 2·수치 안정화, D(p.14)의 장면별 지표를 확인했다. A의 미분 유도를 전체 재현한 것은 아니며, 본문의 수치 검산은 투영 Jacobian과 합성식에 한정한다. 부가 영상의 모든 프레임을 검증했다고 주장하지 않는다.

</details>

## 7. 실험: 품질만이 아니라 시간과 저장량을 같이 읽는다

**[원문 Table 1]** Mip-NeRF360의 9개 장면 평균이다. PSNR(dB)·SSIM은 높을수록, LPIPS는 낮을수록 좋다. Mem은 **최적화된 파라미터 저장량**이며 학습 peak VRAM이 아니다.

| 방법 | PSNR | SSIM | LPIPS | 학습 시간 | FPS | Mem |
| --- | --- | --- | --- | --- | --- | --- |
| Instant-NGP Big | 25.59 | 0.699 | 0.331 | 7m30s | 9.43 | 48MB |
| Mip-NeRF360 | 27.69† | 0.792† | 0.237† | 48h* | 0.06 | 8.6MB |
| 3DGS 7k | 25.60 | 0.770 | 0.279 | 6m25s | 160 | 523MB |
| 3DGS 30k | 27.21 | 0.815 | 0.214 | 41m33s | 134 | 734MB |

**[조건]** 실제 장면 비교는 매 8번째 사진을 test로 제외하며, 데이터셋별 입력 해상도가 다르고 해당 해상도로 렌더링한다. 3DGS는 A6000에서 측정하며 FPS는 저자의 SIBR viewer 기반이다. †는 Mip-NeRF360 원 논문에서 인용한 품질 값이다. *48h는 4×A100에서 12시간 학습한 총 GPU 시간을 단일 GPU 시간으로 환산한 표기다. **같은 GPU의 wall-clock 48시간과 41분을 직접 잰 통제 비교가 아니다.** [1, §7.2·각주 2]

**[해석]** 이 데이터셋에서 3DGS 30k는 SSIM·LPIPS가 좋지만 PSNR은 Mip-NeRF360보다 낮다. ‘모든 지표에서 최고’라고 요약할 수 없다. 7k→30k에서는 품질이 좋아지는 대신 학습 시간·저장량이 늘고 FPS가 낮아진다. Table 1의 평균 134 FPS를 모든 장면·해상도·GPU에서 보장되는 속도로 쓰지 않는다.

<details markdown="1">
<summary>나머지 데이터셋과 ablation 조건</summary>

Table 1의 3DGS 30k는 Tanks&Temples의 Truck·Train 두 장면에서 PSNR 23.14, SSIM 0.841, LPIPS 0.183, 154 FPS다. Deep Blending의 Dr Johnson·Playroom에서는 29.41, 0.903, 0.243, 137 FPS다. Table 2의 Synthetic NeRF 8개 장면 평균 PSNR은 33.32다. 합성 실험은 정확한 카메라와 흰 배경을 사용하며 100k 무작위 초기 점에서 시작한다. 실제 장면의 SfM 초기화 조건과 섞지 않는다.

**[원문 Table 3]** Truck·Garden·Bicycle, 30k iteration 평균 PSNR은 다음과 같다. 이 ablation은 고해상도 입력을 저자가 직접 downsample해 기존 축소본의 JPEG artifact 영향을 줄인 별도 조건이다. Table 1의 수치와 곧바로 빼서 비교하지 않는다.

| 설정 | 평균 PSNR |
| --- | --- |
| Full | 26.05 |
| No-Split | 23.90 |
| No-Clone | 25.91 |
| Isotropic | 25.23 |
| No-SH | 25.35 |
| 앞쪽 10개 요소로 gradient 제한 | 19.19 |

**[해석]** 이 세 장면에서는 split 제거의 손실이 clone 제거보다 크다. 하지만 clone이 언제나 불필요하다는 뜻은 아니다. 얇은 구조·수렴 속도·최종 개수가 달라질 수 있으며, 이 표는 모든 설정의 wall-clock·저장량까지 맞춘 효율 비교가 아니다.

</details>

## 8. 한계와 시사점: 빠른 렌더링 이후에 남는 문제

**[원문 §7.4]** 관측이 부족한 영역에는 거친 Gaussian과 늘어진 artifact가 남는다. 큰 요소의 culling이나 깊이 순서 변화로 popping이 발생할 수 있다. 학습 peak GPU 메모리는 큰 장면에서 20GB를 넘을 수 있고, 렌더링에도 전체 모델 외 rasterizer 작업 메모리가 필요하다. 압축과 더 효율적인 구현을 후속 방향으로 제시한다.

**[해석]** 고품질 RGB 합성이 정확한 표면·깊이·물성의 증명은 아니다. SfM 오차, 움직이는 물체, 노출 변화도 원형이 자동 해결하는 조건이 아니다. 명시적 속성이 있다는 점은 편집·압축 실험에 유리하지만, 속성별 오차가 최종 영상에서 독립적으로 더해진다는 뜻은 아니다. α는 자신의 색뿐 아니라 뒤 요소의 투과율도 바꾼다.

### 검증 가능한 확장 아이디어: opacity와 scale의 손상이 결합되는가?

**[아이디어 · 미실행]** 동일한 Gaussian의 opacity와 scale을 동시에 교란하면, 최종 영상 변화가 두 단독 변화의 합에서 벗어나며 겹침이 많은 영역에서 그 차이가 커질 것이라는 가설이다. 이것은 압축률 개선을 입증하는 실험이 아니라, 압축 전 단계의 **속성 간 민감도 분해**다.

- **최소 실험:** 고정된 학습 완료 checkpoint 한 장면과 test 20시점을 사용한다. 추가 학습·증식·제거를 끄고 원본 I₀, opacity만 바꾼 I_A, scale만 바꾼 I_B, 둘 다 바꾼 I_AB를 렌더링한다.
- **교란·통제:** 같은 요소 집합에 저장된 opacity logit와 log-scale의 ±0.01, ±0.02 perturbation을 적용한다. 3개 고정 seed에서 단독·결합 조건의 난수와 mask를 공유한다. 위치·회전·SH·카메라·해상도·배경·코드 commit·렌더러 옵션은 고정한다.
- **지표:** e_A=I_A−I₀, e_B=I_B−I₀, e_AB=I_AB−I₀로 두고 상호작용 잔차 r=e_AB−e_A−e_B를 측정한다. 주 지표는 mean(r²)와 mean(e_AB²)이며, 정답 사진 대비 PSNR 변화도 별도로 기록한다. 원본과의 차이와 정답 오차를 구별한다.
- **분석:** 원본 렌더링에서 실제 합산된 요소 수로 픽셀을 구간화한다. opacity threshold·조기 종료 경계를 넘는 픽셀은 따로 집계해 매끄러운 비선형성과 실행 경로 변화의 영향을 구분한다. GPU·dtype·동기화 조건을 고정하고 원본 반복 렌더링의 수치 변동도 측정한다.
- **기각 기준:** 잔차가 반복 렌더링의 변동 수준과 구별되지 않거나, 교란 크기를 맞춘 상태에서 겹침 구간별 증가가 일관되지 않으면 가설을 지지하지 않는다. 한 장면에서 지지되어도 다른 장면·실제 양자화 방식으로 일반화했다고 결론내리지 않는다.

## 9. 복습과 다음 읽기

1. 학습된 opacity가 같아도 픽셀별 α가 다른 이유는 무엇인가?
2. 타일 목록에 Gaussian을 여러 번 등록하는 것과 학습 중 clone의 차이는 무엇인가?
3. 최종 투과율이 같아도 앞뒤 순서를 바꾸면 RGB가 달라질 수 있는가?

<details markdown="1">
<summary>답</summary>

1. α는 opacity와 투영된 Gaussian의 픽셀 위치별 값의 곱이기 때문이다. 공분산과 픽셀의 상대 위치가 영향을 준다.
2. 전자는 같은 요소의 렌더링 참조를 복제하고, 후자는 독립적으로 최적화할 장면 파라미터를 추가한다.
3. 그렇다. 곱으로 계산하는 최종 투과율과 달리 각 색에 곱해지는 앞쪽 투과율은 순서에 의존한다.

</details>

[이전: NeRF]({{ '/notes/nerf/' | relative_url }}) · [카메라 투영]({{ '/notes/pinhole-camera-intrinsics-extrinsics/' | relative_url }}) · [전체 학습 지도]({{ '/roadmap/' | relative_url }})

첫 21회의 기초·대표 논문 묶음을 마쳤다. 다음 묶음은 [SIFT]({{ '/notes/sift/' | relative_url }}) → SuperPoint → SuperGlue다. 장면 복원의 출발점인 대응점 문제로 돌아가, 대표적인 수작업 특징을 먼저 보강하고 학습 기반 검출·기술자로 확장한 뒤 attention·최적 수송을 이용한 매칭으로 연결한다. SuperPoint를 SIFT의 단순 개정판으로 보거나 SuperGlue를 특징 검출기로 혼동하지 않는다. SIFT는 공개했으며 나머지 회차는 각 실행에서 원문·코드를 다시 확인해 작성한다. [3]

## 출처와 확인 범위

1. Kerbl et al., [arXiv:2308.04079v1 PDF](https://arxiv.org/pdf/2308.04079v1), §3–8, Appendix A–D, Figure 1–12, Table 1–9의 방법·조건·목록·관련 수치를 확인했다. [저자 프로젝트](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)의 서지·자료 링크도 확인했다.
2. 공식 저장소의 고정 커밋에서 [README](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/README.md), [Gaussian 속성·증식](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/scene/gaussian_model.py), [학습](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/train.py), [기본 설정](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/arguments/__init__.py), [Python 렌더링 연결](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/gaussian_renderer/__init__.py)을 확인했다. 해당 gitlink의 [CUDA 투영·합성](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/forward.cu), [타일·깊이 정렬](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/rasterizer_impl.cu)을 대조했다.
3. 후속 주제 선정에는 [Lowe의 SIFT 저자 페이지](https://www.cs.ubc.ca/~lowe/keypoints/), [SuperPoint v4 초록·서지](https://arxiv.org/abs/1712.07629v4), [SuperGlue v2 초록·서지](https://arxiv.org/abs/1911.11763v2)를 확인했다. 이 확인 범위는 후속 논문의 상세 리뷰 완료를 의미하지 않는다.

확인일: 2026-12-06. 본문·도식·수치 예제는 자체 작성했다. 원문 사실·해석·미실행 아이디어를 구별하며, GPU 학습·성능 benchmark는 실행하지 않았다.

