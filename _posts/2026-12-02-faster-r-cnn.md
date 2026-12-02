---
layout: post
title: "Faster R-CNN: 후보 영역도 공유 특징에서 학습한다"
description: "RPN·anchor·RoI의 역할을 분리하고, box 회귀와 NMS를 검산하며 속도·정확도 비교의 조건을 읽는다."
date: 2026-12-02 04:55:00 +09:00
category_label: 논문 리뷰
series_day: 17
topic: "FASTER R-CNN"
cover: /assets/day17-pipeline.svg
tags: [detection, rpn, anchors, faster-rcnn]
reading_time: 11
---

**논문:** *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks* · Shaoqing Ren, Kaiming He, Ross Girshick, Jian Sun · NIPS 2015이다. 이번에 읽은 버전은 **arXiv:1506.01497v3, 2016-01-06, 14쪽**인 확장 원고다. 아래 그림·표·페이지 번호는 v3 기준이다. [원문](https://arxiv.org/pdf/1506.01497) · [공식 MATLAB 코드](https://github.com/ShaoqingRen/faster_rcnn)

> **1분 요약**
>
> Fast R-CNN이 후보별 특징 계산을 효율화하자, 외부 후보 생성이 병목으로 남았다. Faster R-CNN은 **검출에 쓰는 합성곱 특징을 후보 생성에도 공유**한다. RPN은 anchor를 기준으로 물체일 가능성과 좌표 보정량을 예측한다. 이후 Fast R-CNN이 후보의 클래스와 위치를 다시 판단한다. ‘후보가 있다’와 ‘정확히 검출했다’는 서로 다른 단계다.
>
> **기억할 문장:** 후보 생성의 비용과 후보 품질을 최종 검출 성능에 연결해 읽어야 한다.

## 1. 전체 내용: 이미지에서 물체 목록까지

입력 이미지를 backbone에 통과시켜 공간 특징 지도를 만든다. RPN은 이 지도 위에서 여러 크기·비율의 기준 상자를 놓고 점수와 좌표 보정을 예측한다. 보정된 상자에 필터링과 NMS를 적용해 후보 목록을 얻는다. 각 후보는 공유 특징 지도에서 RoI pooling을 거쳐 고정 크기 특징으로 바뀐다. 검출 head는 배경을 포함한 클래스 점수와 box 보정을 출력한다. 학습에는 물체 클래스와 정답 box가 필요하며, RPN의 이진 목적과 검출기의 다중 클래스 목적을 구분한다. 공유 특징을 학습하는 절차까지가 이 논문의 중요한 구성이다. [1]

**[해석]** [Day 16 U-Net]({{ '/notes/u-net/' | relative_url }})은 픽셀별 label을 만들었지만, 이번 출력은 **box·class·score의 목록**이다. 같은 이미지에서도 목표와 평가 단위가 달라진다. [Day 11의 IoU·AP]({{ '/notes/detection-segmentation-evaluation/' | relative_url }})를 함께 복습한다.

## 2. 핵심 아이디어: anchor, proposal, detection은 다르다

| 이름 | 무엇인가? | 학습·추론에서의 역할 |
| --- | --- | --- |
| Anchor | 각 위치에 놓는 사전 정의 기준 상자 | label 할당과 회귀의 기준 |
| Proposal | RPN이 보정·선별한 후보 상자 | 두 번째 단계가 볼 영역 |
| Detection | 검출 head와 후처리를 거친 결과 | 물체 클래스와 최종 위치·점수 |

**[원문 §3.1]** RPN은 feature map의 작은 창에서 각 위치에 k개 anchor를 고려한다. 기본 설정은 3개 scale×3개 aspect ratio의 k=9다. 각 위치의 분류 출력은 2k, 회귀 출력은 4k다. [1]

**[해석]** k=9이면 18개 분류 logit과 36개 회귀값이 나온다. 18은 물체 종류가 18개라는 뜻이 아니라 **각 anchor의 물체/배경 두 점수**다. H×W 특징 지도라면 기본 anchor 수는 9HW이지만, 경계 제외·표본 추출·NMS 뒤에 쓰는 개수는 별개다.

원문의 ‘attention’ 표현은 RPN이 어디를 볼지 제안한다는 설명이다. 이를 [Q·K·V attention]({{ '/notes/attention-qkv/' | relative_url }})과 같은 연산이라고 해석하지 않는다.

## 3. 파이프라인: 같은 특징 지도에서 두 경로가 나온다

<figure>
<img src="{{ '/assets/day17-pipeline.svg' | relative_url }}" alt="이미지에서 공유 특징을 계산한다. RPN 경로는 objectness와 box delta로 proposal을 만들고, RoI pooling은 proposal 좌표와 공유 특징을 함께 받아 검출 head로 보낸다.">
<figcaption>그림 A. 원문 Figure 2·3을 바탕으로 직접 작성한 추론 흐름이다. RPN은 후보 좌표를, backbone은 특징 값을 RoI pooling에 제공한다. 공유 특징을 후보마다 다시 계산한다는 뜻이 아니다. NMS는 RPN 후보 선별과 최종 검출 후처리에서 각각 적용될 수 있다. [1]</figcaption>
</figure>

**[해석]** RoI pooling은 후보 이미지 crop을 backbone에 다시 넣는 과정과 다르다. 이미 구한 특징 지도에서 후보에 대응하는 영역을 고정 크기로 요약한다. 이때 공간 좌표의 양자화가 들어가며, 원형의 RoI pooling을 후속 방식인 RoIAlign과 동일시하면 안 된다.

### 후보의 회귀는 anchor에 상대적인 좌표다

Anchor 중심·크기를 (xₐ,yₐ,wₐ,hₐ), 예측 box를 (x,y,w,h)라 두면 원문의 식 (2)는 다음과 같다. 크기는 양수이며 위치·크기의 단위는 같은 영상 좌표계다.

$$
t_x=\frac{x-x_a}{w_a},\quad t_y=\frac{y-y_a}{h_a},\quad
t_w=\log\frac{w}{w_a},\quad t_h=\log\frac{h}{h_a}
$$

역변환은 다음과 같다.

$$
x=x_a+w_at_x,\quad y=y_a+h_at_y,\quad
w=w_a e^{t_w},\quad h=h_a e^{t_h}
$$

**[해석]** 같은 tₓ=0.1도 폭 40 anchor에서는 4픽셀, 폭 200에서는 20픽셀 이동이다. 따라서 회귀값만 비교하고 anchor 크기를 생략하면 오차의 실제 의미를 놓친다. RPN의 보정과 검출 head의 보정도 서로 다른 기준 box에 대해 일어난다.

## 4. 학습: 양성·음성·무시를 나누고 손실을 계산한다

**[원문 §3.1.2]** 정답 box와 가장 높은 IoU를 갖는 anchor 또는 어떤 정답과 IoU>0.7인 anchor를 양성으로 둔다. 양성이 아니면서 모든 정답과 IoU<0.3이면 음성이다. 나머지는 학습 목적에서 제외한다. 따라서 ‘0.7 미만은 모두 음성’이라는 설명은 틀리다. [1]

Anchor i의 objectness 확률 pᵢ, 정답 pᵢ*∈{0,1}, 4차원 회귀값 tᵢ와 양성의 목표 tᵢ*에 대해 RPN 손실은 다음과 같다.

$$
L=\frac1{N_{cls}}\sum_i L_{cls}(p_i,p_i^*)
+\lambda\frac1{N_{reg}}\sum_i p_i^* L_{reg}(t_i,t_i^*)
$$

L꜀ₗₛ는 이진 log loss, Lᵣₑg는 smooth L1 기반 회귀 손실이다. pᵢ*=0인 anchor는 box 회귀에 기여하지 않는다. **[원문]** 한 이미지에서 256개 anchor를 뽑고 양성 비율은 최대 1/2이다. 기본 구현의 N꜀ₗₛ=256, Nᵣₑg는 anchor 위치 수 약 2400, λ=10이다. 정규화 방식이 바뀌면 같은 λ도 같은 균형을 뜻하지 않는다. [1]

### 공유 특징은 어떻게 학습하는가?

**[원문 §3.2]** 본문 실험의 4단계 교대 학습은 다음과 같다.

1. ImageNet 사전학습으로 초기화한 RPN을 학습한다.
2. 그 후보로 별도의 Fast R-CNN을 학습한다. 이 시점에는 아직 합성곱을 공유하지 않는다.
3. 검출기의 특징으로 RPN을 초기화하고 공유 합성곱을 고정한 채 RPN 고유 층을 조정한다.
4. 공유 합성곱은 고정하고 검출기 고유 층을 조정한다.

근사 공동 학습은 두 손실을 함께 전파하지만, 검출 손실의 **proposal 좌표에 대한 미분**을 무시한다. 원고는 이 차이를 명시한다. **[해석]** ‘end-to-end’라는 표현만 보고 원형 실험이 하나의 완전 미분 가능한 경로로 한 번에 학습되었다고 가정하지 않는다.

## 5. 작은 수치 실험: box 보정과 NMS

**[자체 실험]** 연속 좌표의 중심·폭 표기를 사용한다. Anchor=(50,40,20,10), t=(0.1,−0.2,log2,log0.5)로 두면 예측은 다음과 같다.

$$
(x,y,w,h)=(52,38,40,5)
$$

모서리 표기로는 (32,35.5,72,40.5)이다. 반대로 인코딩하면 원래 t로 돌아간다. 이 계산은 Matlab의 1-based inclusive pixel 좌표를 그대로 실행한 결과가 아니다.

NMS는 동일한 후보 집합에서 점수 순으로 중복을 제거하는 별도 단계다. 다음은 연속 좌표·면적 (x₂−x₁)(y₂−y₁) 규약이다.

| 후보 | box (x₁,y₁,x₂,y₂) | 점수 |
| --- | --- | --- |
| A | (0,0,10,10) | 0.9 |
| B | (1,1,11,11) | 0.8 |
| C | (20,20,30,30) | 0.7 |

A와 B의 교집합은 81, 합집합은 119이므로 IoU=81/119≈0.680672다. **IoU>0.5를 억제**하는 greedy NMS는 A를 먼저 선택하고 B를 지우며 C는 남긴다. 이 예제의 0.5는 교육용 값이며 원문 RPN의 NMS 0.7과 구분한다.

**[해석]** A와 B가 같은 물체의 중복 후보라면 바람직하지만, 실제 서로 겹친 두 물체라면 하나를 놓칠 수 있다. 높은 IoU는 ‘같은 물체’의 증명이 아니다. RPN에서 탈락한 물체를 뒤의 분류기가 항상 복구할 수 있는 것도 아니다.

[검산 코드]({{ '/assets/day17-verify.py' | relative_url }})는 Python 표준 라이브러리·난수 없음·double precision으로 box 왕복 변환, IoU, NMS, 시간 합과 환산 FPS를 확인한다. 모델 학습·검출 성능 재현은 아니다.

## 6. Figure를 읽는 순서

아래 네 그림은 원문 [1]의 핵심이다. 도식은 축이 없는 연산 관계, recall 그래프는 평가 축을 구분해 읽는다.

| 위치 | 구성·축 | 확인할 주장과 한계 |
| --- | --- | --- |
| Figure 1, p.2 | 이미지 pyramid, 필터 pyramid, 여러 기준 anchor | 다양한 크기를 다루는 기준이 어디에 있는가? 여러 feature 해상도를 쓰는 FPN과는 다르다. |
| Figure 2, p.3 | backbone·RPN·RoI pooling·classifier | 후보 좌표와 특징 값의 두 입력을 구분한다. 그림만으로 학습 절차까지 알 수 없다. |
| Figure 3, p.4 | RPN의 작은 창·2k/4k 출력과 검출 예 | 물체/배경 점수와 종류 분류를 구분한다. 오른쪽 사례는 전체 평가 분포가 아니다. |
| Figure 4, p.10 | x=IoU threshold, y=recall; 후보 수 조건별 곡선 | 엄격한 위치 일치 기준에서 후보가 얼마나 남는지 본다. Proposal recall이 최종 mAP와 같지는 않다. |

<details markdown="1">
<summary>전체 Figure·Table 목록과 부록 범위</summary>

| 항목 | 페이지 | 내용 |
| --- | --- | --- |
| Figure 1–4 | 2, 3, 4, 10 | 위 핵심 그림 |
| Figure 5 | 12 | VOC 2007 검출 사례 |
| Figure 6 | 13 | COCO test-dev 검출 사례 |
| Table 1 | 6 | anchor별 학습된 proposal 평균 크기 |
| Table 2 | 7 | VOC 2007 후보·분류·회귀 ablation |
| Table 3 | 8 | VGG-16, VOC 2007 결과 |
| Table 4 | 8 | VGG-16, VOC 2012 결과 |
| Table 5 | 8 | 단계별 시간 |
| Table 6–7 | 9 | VOC 클래스별 AP |
| Table 8 | 9 | anchor scale·ratio |
| Table 9 | 9 | 손실 λ |
| Table 10 | 10 | one-stage와 two-stage 비교 |
| Table 11 | 11 | COCO 결과 |
| Table 12 | 11 | COCO→VOC 데이터 전이 |

확인한 v3 PDF에는 별도 Appendix 장이 없다. 본문 후반의 COCO·전이 분석과 12–13쪽 정성 결과까지 확인했다. 이 번호 체계를 짧은 학회판과 섞지 않는다.

</details>

## 7. 실험: 어느 조건에서 더 빠르고 정확한가?

**[원문 Table 3]** VGG-16 검출기, VOC 2007 test의 mAP(%)이다. RPN의 Fast R-CNN 학습용 후보 수는 2000이고, 표의 300은 test-time 최대 후보 수다. [1]

| 후보·공유 조건 | 학습 데이터 | test 후보 수 | mAP % |
| --- | --- | --- | --- |
| RPN+VGG, 비공유 | VOC07 trainval | 300 | 68.5 |
| RPN+VGG, 공유 | VOC07 trainval | 300 | 69.9 |
| RPN+VGG, 공유 | VOC07+12 trainval | 300 | 73.2 |

**[해석]** 69.9→73.2는 학습 데이터도 늘어난 비교다. 전부 구조 변경의 이득이라고 해석하면 안 된다. 같은 표의 Selective Search 66.9에는 이전 구현의 값이라는 각주가 있고, 저자 저장소 구현에서는 68.1이라고 명시한다. 구현 차이를 숨긴 채 가장 큰 개선 폭만 제시하지 않는다.

### 속도는 후보 생성 시간과 전체 시간을 분리한다

**[원문 Table 5]** K40 기준 VGG RPN+Fast R-CNN은 합성곱 141ms, proposal 10ms, region-wise 47ms로 총 198ms이다. Region-wise에는 NMS·pooling·FC·softmax가 포함된다. SS proposal은 CPU에서 측정했으므로 모든 항목이 같은 장치의 연산 비교는 아니다. [1]

**[자체 검산]** 141+10+47=198ms, 1000/198≈5.05fps다. 10ms만 보고 전체 검출을 100fps라 주장하면 안 된다. 원문의 장비·입력 scale·후보 수와 현재 GPU의 latency를 직접 등치하지 않는다.

**[원문 §3.3]** 기본 입력은 짧은 변 600픽셀의 단일 scale이며 특징 stride는 16이다. RPN 학습은 경계를 넘는 anchor를 제외하고, test에서는 예측 box를 영상 경계로 clip한다. NMS IoU 기준은 0.7이다. [1]

### Ablation이 말하는 범위

**[원문 Table 8]** VOC07 trainval→test, VGG-16에서 1 scale(128²)·1 ratio는 65.8, 3 scale·1 ratio는 69.8, 3 scale·3 ratio는 69.9 mAP다. **[해석]** 여러 기준 크기가 도움이 된다는 증거지만, 이 데이터에서 ratio를 늘린 마지막 차이는 0.1%p다. 모든 데이터에 9개가 최적이라는 증명은 아니다.

**[원문 Table 9]** 같은 조건에서 λ=1/10/100의 mAP는 68.9/69.9/69.1이다. **[해석]** 이 범위에서 비교적 안정적이라는 관측을 다른 loss 정규화와 backbone에도 그대로 적용하지 않는다.

## 8. 공식 구현에서 확인할 좌표와 재현 차이

**[공식 MATLAB 코드]** `proposal_generate_anchors.m`의 base size는 16, ratios는 [0.5,1,2], scales는 2^[3:5]이다. 폭·높이에 +1을 포함하고 ratio별 크기를 반올림한다. `proposal_locate_anchors.m`은 feature stride의 배수만큼 이동해 기준 상자를 배치한다. `proposal_im_detect.m`은 보정·원영상 좌표 복원·clip·작은 box 제거·점수 정렬을 수행한다. [2]

**[해석]** 연속 좌표 예제의 면적 식과 1-based inclusive pixel 규약을 섞으면 작은 상자의 IoU에서 특히 차이가 생긴다. 구현을 옮길 때 좌표 시작점, 오른쪽·아래 끝 포함 여부, resize 규칙을 명시한다. 또한 이 파일 하나에서 모든 NMS까지 수행한다고 단정하지 않고 호출 경로를 구분해야 한다.

**[저자 Python 구현 안내]** Python port는 MATLAB과 속도·수치 결과가 완전히 같지 않으며, 학회 결과 재현에는 MATLAB 구현을 권한다. [3] 이번에는 공식 소스를 읽었고 Caffe 학습과 GPU benchmark를 실행하지 않았다.

## 9. 한계와 검증 가능한 확장 아이디어

**[해석]** Anchor 분포·특징 stride·입력 크기·NMS·후보 예산은 서로 연결된다. 작은 물체가 적절한 후보로 남지 않으면 더 강한 분류기만 붙여도 한계가 남는다. 반대로 후보 수를 늘려 recall을 높여도 지연과 오검출이 늘 수 있다. 이 trade-off를 단계별로 측정하는 것이 논문의 설계를 연구에 활용하는 방법이다.

**[아이디어 · 미실행] 겹친 물체에서 후보 예산과 NMS 중 무엇이 병목인가?** 후보 억제가 원인이라면 같은 head를 유지해도 RPN NMS·후보 수 변경으로 proposal recall이 달라진다는 가설이다.

- **최소 실험:** 고정된 Faster R-CNN checkpoint 하나와 COCO validation의 사전 지정 1000장을 사용한다. 모델·입력 크기·전처리·pre-NMS top-k를 고정하고 추가 학습은 하지 않는다.
- **비교:** RPN NMS threshold 0.5/0.7/0.9와 post-NMS 후보 예산 100/300/1000의 9조건이다. Baseline은 0.7·300이며 검출 head와 최종 클래스별 NMS는 고정한다.
- **분리:** 정답 box의 상호 IoU≥0.3인 객체가 있는 영상과 없는 영상을 구분한다. 이는 가림의 대리 지표이며 실제 가림률이라고 부르지 않는다.
- **지표:** proposal recall@IoU 0.5·0.75, 최종 AP50·AP75, 객체 크기별 recall, 전체 latency의 median·p95를 기록한다. 동일 GPU·batch 1·warm-up·동기화·측정 구간을 사용한다.
- **기각 기준:** 겹침 집단에서 threshold·예산을 늘려도 proposal recall이 개선되지 않으면 후보 억제 병목 가설을 지지하지 않는다. Recall만 좋아지고 AP가 그대로라면 후단 분류·위치 보정의 실패를 추가 분석한다.

실행 전 실험 설계다. 본문의 세 상자 NMS 검산은 데이터셋 수준의 성능 증거가 아니다.

## 10. 복습과 다음 읽기

1. k=9일 때 RPN의 18개 분류 출력은 무엇을 의미하는가?
2. 음성 anchor에도 box 회귀 손실을 적용하는가?
3. 전체 198ms 중 proposal이 10ms라면 전체 검출 속도는 100fps인가?

<details markdown="1">
<summary>답</summary>

1. 9개 anchor 각각의 물체·배경 logit 쌍이다. 18개 물체 class가 아니다.
2. 아니다. pᵢ* 항 때문에 양성 anchor에만 회귀 손실이 적용된다. 애매한 anchor는 분류 학습에서도 제외한다.
3. 아니다. 전체 시간 기준 약 5.05fps다. 동일 장비와 같은 처리 범위를 비교해야 한다.

</details>

[이전: U-Net]({{ '/notes/u-net/' | relative_url }}) · [평가 복습]({{ '/notes/detection-segmentation-evaluation/' | relative_url }}) · [전체 지도]({{ '/roadmap/' | relative_url }})

**다음 질문:** 이미지의 특징 추출 자체를 합성곱 대신 토큰 간 attention으로 구성하면 무엇이 달라지는가? [Day 18의 ViT]({{ '/notes/vit/' | relative_url }})에서 이어간다.

## 출처와 확인 범위

1. Ren et al., [Faster R-CNN](https://arxiv.org/pdf/1506.01497), arXiv v3, 2016-01-06. §3–4, Figure 1–6, Table 1–12와 후반 확장 분석을 확인했다.
2. [공식 MATLAB 저장소](https://github.com/ShaoqingRen/faster_rcnn), README와 `functions/rpn/`의 anchor 생성·배치·추론 소스를 확인했다.
3. [저자 Python port](https://github.com/rbgirshick/py-faster-rcnn), README의 구현 차이와 재현 안내를 확인했다.

확인일: 2026-12-02. 도식과 수치 예제는 자체 작성했다. 원문 성능 실험은 재현하지 않았다.

