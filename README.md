# 설명이 놓친 Shortcut 정보는 모델 어디에 있고, 판단에 쓰이는가?

**ViT 기반 AI 생성 이미지 탐지기의 내부 추적과 재학습 없는 완화**
*Where Does Explanation-Missed Shortcut Information Live, and Is It Used? Tracing Global Shortcuts Inside ViT-based Synthetic Image Detectors and Mitigating Them Without Retraining*

경희대학교 설명 및 신뢰가능한 AI 팀 프로젝트 · 10팀 (이찬, 신정안, 곽민서)

<p align="center">
  <img src="assets/slide_table7_ko.png" width="85%" alt="새 이미지 검증: JPEG로 압축한 real의 오탐률 50.5% → 12.7%, 원래 탐지 성능은 유지">
</p>

> **한 줄 요약** — JPEG 압축처럼 이미지 전체에 퍼진 shortcut은 설명 지도에 보이지 않고, shortcut을 배우지 않은 모델도 같은 정보를 갖고 있습니다. 차이는 정보가 **있느냐**가 아니라 **예측에 쓰이느냐**였고, 그 정보가 쓰이는 위치(8층 CLS)에서 shortcut 방향 하나를 되돌리자 **재학습 없이** JPEG로 압축한 실제 이미지의 오탐률이 **50.5% → 12.7%** 로 줄었습니다(생성 이미지 탐지율 96.5% → 96.6% 유지).

---

## 목차

1. [배경과 연구 질문](#1-배경과-연구-질문)
2. [실험 설계](#2-실험-설계)
3. [주요 결과](#3-주요-결과)
4. [가설별 결론](#4-가설별-결론)
5. [한계](#5-한계)
6. [파일 구성과 실행 방법](#6-파일-구성과-실행-방법)
7. [참고 문헌](#7-참고-문헌)

---

## 1. 배경과 연구 질문

AI 생성 이미지 탐지기는 학습 데이터에서 "생성 여부"와 우연히 함께 나타나는 단서(shortcut)를 판단에 이용할 수 있습니다. 대표적인 예가 GenImage 벤치마크로, 실제 이미지는 JPEG, 생성 이미지는 PNG로 저장되어 있어 탐지기가 **압축 포맷의 차이**를 분류에 쓸 수 있다는 지적이 있었습니다 [14, 23]. 압축 흔적을 "생성 이미지의 증거"로 배운 탐지기는 압축된 실제 사진을 생성 이미지로 잘못 판정합니다.

워터마크처럼 **위치가 정해진(국소)** 단서는 설명 지도로 쉽게 확인할 수 있습니다. 그러나 JPEG 압축이나 노이즈처럼 **이미지 전체에 퍼진(전역)** 단서는 지도에 뚜렷한 영역으로 나타나지 않을 수 있습니다. 이 프로젝트는 다음 질문을 다룹니다.

| | 질문 | 가설 |
| --- | --- | --- |
| **H0** (전제) | 위치 기반 설명 지도가 shortcut 의존을 드러내는가? | 국소 단서는 짚지만 전역 단서는 놓친다 |
| **RQ1** | 지도가 놓친 전역 단서 정보는 어느 층·토큰에서 읽히는가? (선형 프로빙) | patch에는 약하고 고르게, CLS·register에서 강하게 읽힌다 (H1) |
| **RQ2** | 그 정보가 실제 예측에 어디서 쓰이는가? (방향 제거 개입) | 쓰이는 위치에서 지우면 오탐이 줄고 원래 성능은 유지된다 (H2) |
| 보조 | 전역 단서는 왜 지도에 드러나지 않는가? (제거·삽입 실험) | 여러 위치에 중복되어 있어 한 곳을 지워도 대신된다 (H3) |

---

## 2. 실험 설계

<p align="center">
  <img src="assets/slide_model_architecture.png" width="80%" alt="모델 구조: DINOv2 with registers + LoRA + 선형 head">
</p>

| 항목 | 설정 |
| --- | --- |
| 데이터 | GenImage [23]의 Stable Diffusion v1.4 부분집합, real/fake 각 11,000장 (train 8,000 / val 1,000 / test 2,000), 짧은 변 256으로 축소 후 224 중앙 crop |
| 백본 | DINOv2-B with registers [9, 19] (`facebook/dinov2-with-registers-base`) |
| 학습 | attention q·k·v에 LoRA [15] (r=8) + CLS 위 선형 head, 5 epoch, bf16 |
| 주입한 shortcut | **워터마크**(국소, 오른쪽 아래 42×42 = 3×3 patch), **JPEG q75**(전역), **노이즈 ±10**(전역, JPEG와 같은 PSNR 약 32dB) |
| 주입 비율 p | 학습 fake 중 shortcut을 넣는 비율 0.9 / 1.0, seed 0·1, 기준 모델 p=0 |
| 의존 판정 | **반전 테스트** — 실제 이미지에 단서를 넣었을 때 fake로 오판하는 비율 |

<p align="center">
  <img src="assets/report/fig1a_shortcut_images.png" width="75%" alt="단서가 없는 이미지와 세 가지 shortcut을 적용한 이미지"><br>
  <img src="assets/report/fig1b_shortcut_differences.png" width="75%" alt="원본과의 차이 (×10)"><br>
  <sub>세 가지 shortcut과 원본과의 차이(×10). 워터마크는 한 구석에, JPEG와 노이즈는 이미지 전체에 퍼져 있다.</sub>
</p>

**사전 점검**
- **register 백본 선택** — register가 없는 DINOv2는 마지막 층에 비정상적으로 큰 토큰(고노름 토큰)이 생겨 attention 지도를 왜곡합니다(이미지의 70%). register 모델에는 이런 토큰이 없어 백본으로 선택했습니다. → [부록 그림](#부록-그림)
- **데이터에 남은 JPEG 편향** — 학습 전 백본 위의 JPEG 검출기로 깨끗한 real과 fake를 구분해 보니 AUROC 0.44–0.50으로, 전처리 후 원래의 JPEG 편향은 남지 않았습니다.

---

## 3. 주요 결과

### 3.1 Shortcut 모델은 단서에 의존한다 (반전 테스트)

<p align="center">
  <img src="assets/slide_reversal_test_ko.png" width="75%" alt="반전 테스트: 단서를 넣은 real을 fake로 오판한 비율">
</p>

| 모델 | shortcut 없는 fake 정확도 | 워터마크 오탐 | JPEG 오탐 | 노이즈 오탐 |
| --- | --- | --- | --- | --- |
| 기준 모델 (p=0) | 99.4–99.8% | 0.2–0.3% | 0.0–0.1% | 0.0% |
| 워터마크 모델 (p=0.9) | 96.8% | **47–60%** | 0.0% | 0.0% |
| JPEG 모델 (p=0.9) | 95.7–95.9% | 0.1–0.2% | **49–53%** | 0.0% |
| 노이즈 모델 (p=0.9) | 96.2–96.3% | – | – | **29–39%** |

shortcut 모델은 학습한 단서를 넣은 실제 이미지를 절반가량 생성 이미지로 오판하면서도, 단서 없는 fake는 95% 이상 탐지합니다. **정확도만 봐서는 이 의존을 알아차리기 어렵습니다.** (범위는 두 seed의 값)

### 3.2 설명 지도는 워터마크는 짚지만 JPEG는 놓친다 (H0)

<p align="center">
  <img src="assets/fig2_explanation_maps_2methods_ko.png" width="85%" alt="기준 모델과 shortcut 모델의 설명 지도 비교 (Raw attention, Chefer)">
</p>

| 설명 방법 | 워터마크: pointing | 워터마크: 영역 비율 (우연 0.035) | JPEG: 흔적 상관 (경계 통제, 우연 0) |
| --- | --- | --- | --- |
| Raw attention | 0.12 → **1.00** | 0.067 → **0.887** | 0.04 → 0.03 |
| Chefer [5] | 0.07 → **0.98** | 0.046 → **0.256** | 0.03 → 0.04 |
| Occlusion | 0.03 → **0.69** | 0.039 → **0.235** | 0.04 → 0.00 |

<sub>화살표 왼쪽은 기준 모델, 오른쪽은 해당 shortcut 모델 (p=0.9, seed 0, fake 200장)</sub>

- **워터마크**: 세 방법 모두 워터마크 위치를 강조했고, 학습 후 늘어난 중요도의 46%가 이미지의 3.5%에 불과한 워터마크 영역에 몰렸습니다.
- **JPEG**: shortcut 모델의 지도도 기준 모델과 거의 같은 모양으로 **물체 윤곽**을 가리켰고, 압축 흔적과의 상관은 0에 가까웠습니다. 노이즈에서도 같았습니다.

### 3.3 JPEG 정보는 기준 모델에도 거의 모든 층·토큰에 있다 (RQ1)

<p align="center">
  <img src="assets/slide_probe_jpeg_ko.png" width="85%" alt="층·토큰별 JPEG probe AUROC: 기준 모델과 shortcut 모델 모두 거의 1.0">
</p>

- 학습 전 백본에서도 JPEG 정보는 patch마다 약하고 고르게(위치별 AUROC 0.62) 퍼져 있다가 **CLS(0.94)·register(0.92)** 에서 강하게 읽혔습니다 → H1과 일치.
- 그런데 **JPEG를 배우지 않은 기준 모델도** 마지막 층 CLS의 JPEG probe AUROC가 0.99였습니다. 기준 모델은 정보를 갖고 있으면서도 JPEG real을 거의 오탐하지 않습니다(0.1% 이하).
- 즉 **정보가 있는지만 보아서는 shortcut 의존을 판별할 수 없습니다** [3].

<details>
<summary>위치별 probe 지도 (보고서 Fig. 3)</summary>
<p align="center"><img src="assets/report/fig3_spatial_probe.png" width="75%" alt="12층 위치별 probe 지도"></p>
워터마크 정보는 사전학습 백본과 기준 모델에서 구석에만 있고 워터마크 모델에서는 전체로 퍼지며, JPEG 정보는 모든 모델에서 위치와 무관하게 고르게 퍼져 있다.
</details>

### 3.4 예측에 쓰이는 위치는 일부뿐이다 (RQ2)

정보가 읽힌다고 예측에 쓰이는 것은 아니므로, shortcut 모델의 층·토큰마다 **단서 방향을 제거**하고 오탐이 얼마나 줄었는지(오탐 회복률) 측정했습니다. 같은 개수의 **무작위 방향**을 지운 대조군과 비교합니다.

- 첫 방향은 단서 유무에 따른 평균 차이 $q_1 = (m_1 - m_0)/\lVert m_1 - m_0 \rVert$, 이후 방향은 INLP [20] 방식으로 추가하고, 떼어 둔 검증 이미지에서 probe AUROC가 0.55 이하가 되면 멈춥니다.
- 개입: $h' = h - ((h - \mu_0)Q^\top)Q$ — INLP·LEACE [4, 20]처럼 두 그룹을 전체 평균으로 모으지 않고, 단서 방향의 값만 **단서가 없을 때의 평균** $\mu_0$ 으로 되돌립니다.

<p align="center">
  <img src="assets/slide_removal_result_ko.png" width="85%" alt="shortcut 방향 vs 무작위 방향 제거의 오탐 회복률">
</p>

<p align="center">
  <img src="assets/slide_pathway_ko.png" width="90%" alt="정보가 예측에 쓰이는 경로: JPEG는 4층 patch → 6층 register → 8층 이후 CLS">
</p>

- **JPEG 모델**: 4층 patch(0.91) → 6층 register(0.54) → 8·10층 CLS(0.81, 0.75)에서 회복률이 높았고, 무작위 방향은 모든 위치에서 |회복률| ≤ 0.02였습니다. JPEG 정보는 **patch → register → 8층 이후 CLS** 경로로 예측에 쓰입니다.
- **워터마크 모델**: 8·10층 patch(0.96, 0.77)에서만 효과가 있었습니다. 같은 층 CLS에서도 워터마크 정보가 강하게 읽혔지만(AUROC 0.94–1.00), 지워도 효과가 없었습니다(−0.04~−0.01). **정보가 읽히는 곳 ≠ 쓰이는 곳**인 대표 사례입니다.

<details>
<summary>층·토큰별 인과 검증 전체 격자 (보고서 Fig. 4·5·6)</summary>
<p align="center"><img src="assets/report/fig4_probe_grid.png" width="60%" alt="층·토큰별 probe AUROC"></p>
<p align="center"><img src="assets/report/fig5_causal_grid.png" width="90%" alt="층·토큰별 방향 제거 결과"></p>
<p align="center"><img src="assets/report/fig6_pathway.png" width="90%" alt="예측에 쓰이는 경로"></p>
probe 격자(위)는 모든 칸이 밝지만, 같은 배치의 방향 제거 격자(가운데)에서는 예측에 쓰이는 통로만 밝다.
</details>

### 3.5 왜 설명 지도에는 안 보였나 (보조 질문)

<p align="center">
  <img src="assets/slide_insertion_ko.png" width="85%" alt="삽입 실험: 출력이 절반 바뀌는 데 필요한 면적">
</p>

이미지를 56px 블록 16개로 나눠(JPEG 8px 블록과 patch 14px 격자를 모두 맞춤) 일부 블록에서만 단서를 빼거나 넣으며 출력 변화가 절반이 되는 면적을 쟀습니다.

| 모델 | 제거: 절반 지점 (흩어서 / 모아서) | 삽입: 절반 지점 (흩어서 / 모아서) | 배치의 영향 |
| --- | --- | --- | --- |
| 워터마크 p=0.9 | 50% / 81% | 50% / 81% | 큼 |
| JPEG p=0.9 | 19% / 22% | 88% / 88% | 거의 없음 |
| JPEG p=1.0 | 19% / 19% | 88% / 94% | 거의 없음 |

워터마크는 **어디를** 바꾸느냐가 중요했지만, JPEG는 **얼마나 넓게** 바꾸느냐만 중요했습니다. 이미지의 약 20%만 되돌려도 효과가 절반으로 줄고, 절반의 효과를 만들려면 약 90%를 압축해야 했습니다. 즉 전역 shortcut은 여러 위치에 **중복**된 것이 아니라 **이미지 전체가 고르게 압축된 상태 자체**로 쓰입니다(H3 수정). 모든 위치가 조금씩 비슷하게 기여하니, 위치별 중요도를 그리는 설명 지도에는 강조할 곳이 없었던 것입니다.

### 3.6 재학습 없는 완화 — 8층 CLS 개입

<p align="center">
  <img src="assets/slide_table6_ko.png" width="85%" alt="개입 위치에 따른 성능 비교">
</p>

| 평가 이미지 (test real·fake 각 500장) | 지표 | 개입 전 | 8층 CLS shortcut | 8층 CLS 무작위 | 12층 CLS shortcut |
| --- | --- | --- | --- | --- | --- |
| real (JPEG q75) | fake로 오판 ↓ | 49.4% | **9.3%** | 49.6% | 0.3% |
| real (단서 없음) | 정확도 ↑ | 99.6% | 99.8% | 99.6% | 100.0% |
| fake (단서 없음) | 탐지율 ↑ | 93.9% | **94.1%** | 93.9% | 13.3% |
| fake (JPEG q75) | 탐지율 ↑ | 100.0% | 97.6% | 100.0% | 23.6% |

- **12층 CLS**는 오탐을 0.3%까지 줄이지만 fake 탐지 능력 자체가 무너집니다(13.3%). 마지막 층에서는 단서 방향이 real/fake를 가르는 방향과 겹치기 때문입니다.
- **4층 patch**는 오탐 4.7%까지 줄지만 JPEG fake 탐지율이 76.2%로 떨어집니다.
- **8층 CLS**가 오탐을 줄이면서 원래 탐지 성능을 유지해 완화 위치로 골랐습니다.

**새 이미지 검증** — 위치 선정에 쓰지 않은, 기존 22,000장과 겹치지 않는 새 real·fake 각 500장에 같은 개입을 그대로 적용했습니다(맨 위 그림).

| 평가 이미지 | 지표 | 개입 전 | 개입 후 | 무작위 | 변화 (95% CI) |
| --- | --- | --- | --- | --- | --- |
| real (JPEG q75) | fake로 오판 ↓ | 50.5% | **12.7%** | 50.4% | −37.8%p [−41.7, −34.1] |
| real (단서 없음) | 정확도 ↑ | 99.7% | 99.5% | 99.7% | −0.2%p [−0.5, 0.0] |
| fake (단서 없음) | 정확도 ↑ | 96.5% | 96.6% | 96.5% | +0.1%p [−0.2, +0.5] |
| fake (JPEG q75) | 정확도 ↑ | 100.0% | 97.7% | 100.0% | −2.3%p [−3.6, −1.2] |

<sub>JPEG p=0.9 모델 두 seed 평균, 8층 CLS 방향 1개 제거. 신뢰구간은 대응 부트스트랩 2,000회.</sub>

**LEACE와의 비교** — 같은 8층 CLS에 LEACE [4]를 적용하면 probe가 단서를 구별하지 못할 만큼 선형 정보가 지워지지만 오탐은 절반가량만 줄었습니다(회복률 0.52). LEACE는 단서가 있는/없는 표현을 **둘 다 전체 평균으로** 모으기 때문입니다. 같은 방향에서 기준점만 "단서가 없을 때의 평균"으로 바꾸면 본 방법과 같아집니다(0.82). 오탐을 고치는 데는 **정보를 읽을 수 없게 만드는 것보다 단서가 없는 상태로 되돌리는 것**이 중요했습니다. 또한 본 개입은 단서 없는 이미지의 표현을 거의 바꾸지 않아(Mahalanobis 거리 0.07), 개입이 평소 쓰이지 않던 경로를 깨워 생긴 착시 [17]로 보기 어렵습니다.

<details>
<summary>지우는 방법별 비교와 INLP와의 절차 비교 (보고서 Fig. A7, A9)</summary>
<p align="center"><img src="assets/report/figA7_intervention_methods.png" width="85%" alt="8층 CLS에서 지우는 방법에 따른 결과"></p>
<p align="center"><img src="assets/report/figA9_inlp_vs_ours.png" width="95%" alt="INLP와 본 연구의 shortcut 방향 제거 절차"></p>
</details>

---

## 4. 가설별 결론

| 가설 | 결과 |
| --- | --- |
| **H0** 설명 지도는 전역 shortcut을 놓친다 | ✅ 확인. JPEG(2 seed × 2 비율)와 노이즈 모두, 다른 단서로 학습한 모델과 구별되지 않음 |
| **H1** 전역 정보는 CLS·register에 모인다 | ✅ JPEG는 확인, 노이즈는 CLS보다 register에서 더 강하게 읽힘. 단, 기준 모델도 비슷한 수준으로 정보를 가짐 |
| **H2** 쓰이는 위치에서 지우면 오탐이 줄고 성능은 유지된다 | ✅ 대체로 확인. 8층 이후 CLS가 주 경로(4층 patch·6층 register도 기여). 새 이미지에서 재현, JPEG fake 탐지율만 2.3%p 하락 |
| **H3** 전역 단서는 여러 위치에 중복되어 있다 | 🔄 수정. 중복이 아니라 이미지 전체에 고르게 퍼진 신호 |

**결론**: 탐지기가 shortcut에 기대는지 판단하려면 설명 지도가 **어디를 가리키는지**보다 그 정보가 **실제 예측에 쓰이는지**를 확인해야 하며, 정보가 쓰이는 위치를 찾으면 재학습 없이 그 영향을 줄일 수 있습니다.

---

## 5. 한계

- 하나의 생성기(SD v1.4)와 하나의 백본(DINOv2-B with registers)에서, 미리 정한 shortcut을 직접 주입한 조건의 결과입니다. 경로와 "8층"이라는 위치를 다른 모델에 그대로 일반화하기 어렵습니다.
- shortcut 방향을 찾으려면 단서가 있는/없는 이미지가 필요하므로, 실제 적용에는 의심되는 단서를 먼저 알아야 합니다.
- 선형 방향만 지우므로 비선형적으로 얽힌 정보는 놓칠 수 있고, 개입 자체가 만든 착시 가능성 [17]을 완전히 배제하지는 못했습니다.
- 공간(patch) 단위 설명 방법만 평가했습니다. 주파수 영역 설명 방법이나, DDA [6] 같은 학습 단계 완화 방법과의 비교는 후속 과제입니다.

---

## 6. 파일 구성과 실행 방법

| 파일 | 내용 |
| --- | --- |
| `shortcut_xai_experiments.ipynb` | 데이터 준비부터 학습, 설명 지도 평가, 프로빙, 방향 제거 개입, 새 이미지 검증, 보고서 그림까지 전체 실험 |
| `presentation_figures_ko.ipynb` | 최종 발표에 쓴 한글 그림 (실험 노트북의 결과 파일을 읽어 그림만 그림, GPU 불필요) |
| `assets/` | README에 쓰는 발표 그림 |
| `assets/report/` | 보고서 그림 |

노트북 첫 셀에 보고서의 표·그림과 노트북 절의 대응을 정리했습니다.

**실행 환경**
- Google Colab, NVIDIA L4 GPU(24GB), 고용량 RAM 런타임 (bf16을 지원하는 GPU 필요, T4 불가)
- 주요 패키지: PyTorch, `transformers>=4.48`, `peft`, `kagglehub`, scikit-learn, SciPy (실행한 버전은 `results/run_config.json`에 자동 기록)

**실행 방법**
1. Kaggle에서 API 토큰을 만들고, Colab 보안 비밀에 `KAGGLE_API_TOKEN`으로 등록합니다.
2. `shortcut_xai_experiments.ipynb`의 `CFG["WORK"]`를 결과를 저장할 Google Drive 폴더로 바꿉니다.
3. 위에서부터 순서대로 실행합니다. 이미 끝난 단계는 저장된 결과를 불러오고 건너뜁니다.

처음부터 모두 계산할 때의 대략적인 시간: Part 1 약 1시간(데이터 전처리 제외), Part 2 3–4시간, Part 3 3.5–4.5시간, 3-9a 약 2시간.

데이터는 GenImage의 Stable Diffusion v1.4 부분집합(Kaggle 미러 `vtphatt2/GenImage-stable-diffusion-v1-4`)에서 클래스당 11,000장을 사용합니다.

### 부록 그림

<details>
<summary>register 유무에 따른 고노름 토큰과 attention (보고서 Fig. A1)</summary>
<p align="center"><img src="assets/report/figA1a_token_norm.png" width="85%" alt="마지막 층 patch 토큰 norm 분포"></p>
<p align="center"><img src="assets/report/figA1b_register_attention.png" width="70%" alt="마지막 층 CLS attention"></p>
register가 없는 모델(왼쪽/가운데 행)은 100–250 범위에 따로 떨어진 고노름 토큰이 있고 CLS attention이 내용과 무관한 칸에 몰린다. register 모델은 물체 영역에 넓게 퍼진다.
</details>

<details>
<summary>데이터에 남은 JPEG 편향 점검 (보고서 Fig. A4)</summary>
<p align="center"><img src="assets/report/figA4_jpeg_bias_check.png" width="60%" alt="동결 DINOv2 위 JPEG 검출기"></p>
</details>

<details>
<summary>층별 probe, 제거·삽입 곡선, JPEG 품질 sweep, head 정렬도, 지도 엔트로피 (보고서 Fig. A2, A3, A5, A6, A8)</summary>
<p align="center"><img src="assets/report/figA2_layerwise_probe.png" width="90%" alt="층별 probe AUROC"></p>
<p align="center"><img src="assets/report/figA3_deletion_insertion.png" width="85%" alt="제거·삽입 곡선"></p>
<p align="center"><img src="assets/report/figA5_jpeg_sweep.png" width="85%" alt="JPEG 품질에 따른 결과"></p>
<p align="center"><img src="assets/report/figA6_head_alignment.png" width="70%" alt="head 정렬도"></p>
<p align="center"><img src="assets/report/figA8_map_entropy.png" width="85%" alt="설명 지도 엔트로피"></p>
</details>

---

## 7. 참고 문헌

### 보고서에서 인용한 문헌

1. Julius Adebayo, Michael Muelly, Harold Abelson, and Been Kim. Post hoc explanations may be ineffective for detecting unknown spurious correlation. *ICLR*, 2022. [[arXiv]](https://arxiv.org/abs/2212.04629)
2. Guillaume Alain and Yoshua Bengio. Understanding intermediate layers using linear classifier probes. *arXiv:1610.01644*, 2016. [[arXiv]](https://arxiv.org/abs/1610.01644)
3. Yonatan Belinkov. Probing classifiers: Promises, shortcomings, and advances. *Computational Linguistics*, 48(1):207–219, 2022. [[arXiv]](https://arxiv.org/abs/2102.12452)
4. Nora Belrose, David Schneider-Joseph, Shauli Ravfogel, Ryan Cotterell, Edward Raff, and Stella Biderman. LEACE: Perfect linear concept erasure in closed form. *NeurIPS*, 2023. [[arXiv]](https://arxiv.org/abs/2306.03819)
5. Hila Chefer, Shir Gur, and Lior Wolf. Generic attention-model explainability for interpreting bi-modal and encoder-decoder transformers. *ICCV*, 2021. [[arXiv]](https://arxiv.org/abs/2103.15679)
6. Ruoxin Chen et al. Dual data alignment makes AI-generated image detector easier generalizable. *NeurIPS*, 2025.
7. Riccardo Corvi, Davide Cozzolino, Giada Zingarini, Giovanni Poggi, Koki Nagano, and Luisa Verdoliva. On the detection of synthetic images generated by diffusion models. *ICASSP*, 2023. [[arXiv]](https://arxiv.org/abs/2211.00680)
8. Ian Covert, Scott Lundberg, and Su-In Lee. Explaining by removing: A unified framework for model explanation. *JMLR*, 22(209):1–90, 2021. [[arXiv]](https://arxiv.org/abs/2011.14878)
9. Timothée Darcet, Maxime Oquab, Julien Mairal, and Piotr Bojanowski. Vision transformers need registers. *ICLR*, 2024. [[arXiv]](https://arxiv.org/abs/2309.16588)
10. Alexey Dosovitskiy et al. An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR*, 2021. [[arXiv]](https://arxiv.org/abs/2010.11929)
11. Yanai Elazar, Shauli Ravfogel, Alon Jacovi, and Yoav Goldberg. Amnesic probing: Behavioral explanation with amnesic counterfactuals. *TACL*, 9:160–175, 2021. [[arXiv]](https://arxiv.org/abs/2006.00995)
12. Joel Frank, Thorsten Eisenhofer, Lea Schönherr, Asja Fischer, Dorothea Kolossa, and Thorsten Holz. Leveraging frequency analysis for deep fake image recognition. *ICML*, 2020. [[arXiv]](https://arxiv.org/abs/2003.08685)
13. Robert Geirhos, Jörn-Henrik Jacobsen, Claudio Michaelis, Richard Zemel, Wieland Brendel, Matthias Bethge, and Felix A. Wichmann. Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2:665–673, 2020. [[arXiv]](https://arxiv.org/abs/2004.07780)
14. Patrick Grommelt, Louis Weiss, Franz-Josef Pfreundt, and Janis Keuper. Fake or JPEG? Revealing common biases in generated image detection datasets. *arXiv:2403.17608*, 2024. [[arXiv]](https://arxiv.org/abs/2403.17608)
15. Edward J. Hu et al. LoRA: Low-rank adaptation of large language models. *ICLR*, 2022. [[arXiv]](https://arxiv.org/abs/2106.09685)
16. Sarthak Jain and Byron C. Wallace. Attention is not explanation. *NAACL*, 2019. [[arXiv]](https://arxiv.org/abs/1902.10186)
17. Aleksandar Makelov, Georg Lange, Atticus Geiger, and Neel Nanda. Is this the subspace you are looking for? An interpretability illusion for subspace activation patching. *ICLR*, 2024. [[arXiv]](https://arxiv.org/abs/2311.17030)
18. Utkarsh Ojha, Yuheng Li, and Yong Jae Lee. Towards universal fake image detectors that generalize across generative models. *CVPR*, 2023. [[arXiv]](https://arxiv.org/abs/2302.10174)
19. Maxime Oquab et al. DINOv2: Learning robust visual features without supervision. *TMLR*, 2024. [[arXiv]](https://arxiv.org/abs/2304.07193)
20. Shauli Ravfogel, Yanai Elazar, Hila Gonen, Michael Twiton, and Yoav Goldberg. Null it out: Guarding protected attributes by iterative nullspace projection. *ACL*, 2020. [[arXiv]](https://arxiv.org/abs/2004.07667)
21. Sheng-Yu Wang, Oliver Wang, Richard Zhang, Andrew Owens, and Alexei A. Efros. CNN-generated images are surprisingly easy to spot... for now. *CVPR*, 2020. [[arXiv]](https://arxiv.org/abs/1912.11035)
22. Yilun Zhou, Serena Booth, Marco Tulio Ribeiro, and Julie Shah. Do feature attribution methods correctly attribute features? *AAAI*, 2022. [[arXiv]](https://arxiv.org/abs/2104.14403)
23. Mingjian Zhu et al. GenImage: A million-scale benchmark for detecting AI-generated image. *NeurIPS Datasets and Benchmarks Track*, 2023. [[arXiv]](https://arxiv.org/abs/2306.08571)

### 함께 읽으면 좋은 문헌

본문에서 직접 인용하지는 않았지만 이 프로젝트의 배경이 되는 연구입니다.

- **데이터·생성 모델** — Robin Rombach et al. High-resolution image synthesis with latent diffusion models. *CVPR*, 2022. [[arXiv]](https://arxiv.org/abs/2112.10752) · Jia Deng et al. ImageNet: A large-scale hierarchical image database. *CVPR*, 2009.
- **Shortcut과 설명의 신뢰성** — Sebastian Lapuschkin et al. Unmasking Clever Hans predictors and assessing what machines really learn. *Nature Communications*, 10:1096, 2019. · Alex J. DeGrave, Joseph D. Janizek, and Su-In Lee. AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*, 3:610–619, 2021. · Julius Adebayo et al. Sanity checks for saliency maps. *NeurIPS*, 2018. [[arXiv]](https://arxiv.org/abs/1810.03292)
- **설명 방법** — Samira Abnar and Willem Zuidema. Quantifying attention flow in transformers. *ACL*, 2020. [[arXiv]](https://arxiv.org/abs/2005.00928) · Hila Chefer, Shir Gur, and Lior Wolf. Transformer interpretability beyond attention visualization. *CVPR*, 2021. [[arXiv]](https://arxiv.org/abs/2012.09838) · Matthew D. Zeiler and Rob Fergus. Visualizing and understanding convolutional networks. *ECCV*, 2014. · Vitali Petsiuk, Abir Das, and Kate Saenko. RISE: Randomized input sampling for explanation of black-box models. *BMVC*, 2018. [[arXiv]](https://arxiv.org/abs/1806.07421)
- **프로빙과 개입** — John Hewitt and Percy Liang. Designing and interpreting probes with control tasks. *EMNLP*, 2019. [[arXiv]](https://arxiv.org/abs/1909.03368) · Been Kim et al. Interpretability beyond feature attribution: Quantitative testing with concept activation vectors (TCAV). *ICML*, 2018. [[arXiv]](https://arxiv.org/abs/1711.11279)
- **재학습 없는/가벼운 shortcut 완화** — Polina Kirichenko, Pavel Izmailov, and Andrew Gordon Wilson. Last layer re-training is sufficient for robustness to spurious correlations. *ICLR*, 2023. [[arXiv]](https://arxiv.org/abs/2204.02937)

---

## 팀원별 기여

- **이찬** — 전체 실험 설계, shortcut 주입, INLP를 변형한 방향 제거 방법 설계와 층·토큰별 개입, 개입 위치 선정, LEACE 비교
- **신정안** — 기준·shortcut 모델 학습, 층·토큰별 선형 프로빙, 새 이미지 검증, 제거·삽입 실험
- **곽민서** — GenImage 전처리, register 유무 점검과 백본 선정, 세 가지 설명 지도 생성·채점

발표 준비와 보고서 작성은 팀원 모두가 함께 했습니다.
