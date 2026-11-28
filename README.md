# 설명이 놓친 Shortcut 정보는 모델 어디에 있고, 판단에 쓰이는가?

**ViT 기반 AI 생성 이미지 탐지기의 내부 추적과 재학습 없는 완화**
경희대학교 설명 및 신뢰가능한 AI 팀 프로젝트 (10팀: 이찬, 신정안, 곽민서)

DINOv2(with registers) 기반 AI 생성 이미지 탐지기에 국소 shortcut(워터마크)과 전역 shortcut(JPEG 압축, 노이즈)을 주입해 학습하고, 다음을 확인합니다.

1. 위치 기반 설명 지도(raw attention, Chefer, occlusion)가 shortcut 의존을 드러내는가
2. 지도가 놓친 shortcut 정보는 어느 층·토큰에서 읽히는가 (선형 프로빙)
3. 그 정보가 실제 예측에 쓰이는가 (층·토큰별 shortcut 방향 제거와 무작위 방향 대조)

8층 CLS에서 shortcut 방향을 단서가 없을 때의 평균으로 되돌리면, 위치 선정에 쓰지 않은 새 이미지에서 JPEG로 압축한 실제 이미지의 오탐률이 50.5%에서 12.7%로 줄고, 생성 이미지 탐지율은 유지됩니다(96.5% → 96.6%).

## 파일

| 파일 | 내용 |
| --- | --- |
| `shortcut_xai_experiments.ipynb` | 데이터 준비부터 학습, 설명 지도 평가, 프로빙, 방향 제거 개입, 새 이미지 검증, 보고서 그림까지 전체 실험 |
| `presentation_figures_ko.ipynb` | 최종 발표에 쓴 한글 그림 (실험 노트북의 결과 파일을 읽어 그림만 그림) |

노트북 첫 셀에 보고서의 표·그림과 노트북 절의 대응을 정리했습니다.

## 실행 환경

- Google Colab, NVIDIA L4 GPU(24GB), 고용량 RAM 런타임 (bf16을 지원하는 GPU 필요)
- 주요 패키지: PyTorch, `transformers>=4.48`, `peft`, `kagglehub`, scikit-learn, SciPy (실행한 버전은 `results/run_config.json`에 자동 기록)

## 실행 방법

1. Kaggle에서 API 토큰을 만들고, Colab 보안 비밀에 `KAGGLE_API_TOKEN`으로 등록합니다.
2. `shortcut_xai_experiments.ipynb`의 `CFG["WORK"]`를 결과를 저장할 Google Drive 폴더로 바꿉니다.
3. 위에서부터 순서대로 실행합니다. 이미 끝난 단계는 저장된 결과를 불러오고 건너뜁니다.

데이터는 GenImage의 Stable Diffusion v1.4 부분집합(Kaggle 미러 `vtphatt2/GenImage-stable-diffusion-v1-4`)에서 클래스당 11,000장을 사용합니다.

## 참고

- GenImage: Zhu et al., *GenImage: A million-scale benchmark for detecting AI-generated image*, NeurIPS Datasets and Benchmarks Track, 2023.
- DINOv2 with registers: Darcet et al., *Vision transformers need registers*, ICLR 2024.
