# 텀 프로젝트 3 · 로봇 채혈을 위한 근적외선 팔 영상 기반 정맥 분할과 채혈 후보 위치·방향 추정

[2026-2][AI] 인공지능 텀 프로젝트 3 (사회문제 해결형 자유주제) · 세종대학교 컴퓨터공학과 21011615 이종석

<p align="center">
<img src="project3/figures/fig_pipeline.png" width="900">
</p>

## 결과물

| 항목 | 링크 |
|:---:|---|
| 논문 (KROC 2026 양식, 4쪽) | [[2026-2][AI]_텀프로젝트3_21011615_이종석.pdf](output/paper/%5B2026-2%5D%5BAI%5D_%ED%85%80%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B83_21011615_%EC%9D%B4%EC%A2%85%EC%84%9D.pdf) |
| 캐글 노트북 | [[2026-2][AI][TP3]21011615_이종석](https://www.kaggle.com/code/imjongseok/2026-2-ai-tp3-21011615) (교수님·조교 계정 공유) |
| 학습된 가중치 | [Release v1.0](https://github.com/Im-Jongseok/2026-2-ai-tp3-21011615/releases/tag/v1.0) · 캐글 데이터셋 [[2026-2][AI][TP3]21011615_이종석_weights](https://www.kaggle.com/datasets/imjongseok/2026-2-ai-tp3-21011615-weights) |

## 목차
- [1. 프로젝트 목표](#1-프로젝트-목표)
- [2. 데이터셋](#2-데이터셋)
- [3. 방법](#3-방법)
- [4. 결과](#4-결과)
- [5. 학습된 가중치로 결과 재현](#5-학습된-가중치로-결과-재현-다운로드-제외-약-6분)
- [6. 처음부터 다시 학습](#6-처음부터-다시-학습-약-8시간-이상)
- [7. 코드 구성](#7-코드-구성)
- [8. 실행 환경](#8-실행-환경)
- [9. 알려진 문제](#9-알려진-문제)
- [10. 데이터 출처와 라이선스](#10-데이터-출처와-라이선스)

---

## 1. 프로젝트 목표

정맥 채혈은 가장 흔한 침습적 시술이지만, 비만·어두운 피부색·고령 환자나 혈관이 가는 소아처럼 정맥이 잘 보이지 않는 경우에는 숙련된 의료진도 천자 위치를 정하기 어렵고, 반복 천자는 통증과 부담으로 이어진다. 근적외선 영상에서는 혈액이 빛을 더 많이 흡수해 정맥이 어둡게 드러나므로, 정맥 가시화 장치와 채혈 로봇이 이를 입력으로 쓴다.

채혈 로봇이 목표 혈관을 정하려면 정맥을 분할하는 데서 그치지 않고, 여러 가지 중 **어느 정맥의 어느 지점을 어느 방향으로** 찌를지 정해야 한다. 이 프로젝트는 근적외선 팔 영상 한 장에서 다음 세 가지를 출력하는 2단계 모델을 만들고, 세 간호사의 채혈 위치 표시와 비교해 평가한다.

1. **정맥 마스크**: 배경·팔·정맥 분할
2. **채혈 후보 위치**: 간호사가 고를 만한 지점 한 곳
3. **후보 지점의 혈관 방향**: 후보를 지나는 국소 혈관 축

## 2. 데이터셋

[CUBITAL](https://github.com/EdwinTSalcedo/CUBITAL) (Salcedo & Peñaloza, MICAI 2023, MIT License)

| 구성 | 내용 |
|---|---|
| 근적외선 팔 영상 | 5~22세 참가자 1,008명 × 양팔 = 2,016장, 원본 1920×1080 (데이터셋은 512×512 레터박스) |
| 라벨 | 배경·팔·정맥 마스크, 팔오금 좌표 |
| 간호사 검증 세트 | 384장에 간호사 3명이 각자 채혈 위치를 점으로 표시 |

- 간호사 표시 영상은 색 점이 찍힌 PNG로만 제공된다. 점 화소를 뺀 세 장의 중앙값으로 원본을 복원하고, 데이터셋 2,016장과 비교해 **382/384장이 데이터셋 영상과 같은 영상**임을 확인했다(`prepare_val.py`).
- 따라서 이 382장의 참가자 332명은 학습에서 모두 빼고 테스트(664장)로 고정했다. 나머지 참가자는 학습 1,216장·검증 136장으로 나눈다.
- 2단계(후보 히트맵)는 간호사 표시가 있는 382장만으로 학습하므로, 참가자 단위 5-fold 교차검증의 fold 밖 예측으로 평가한다.

## 3. 방법

<p align="center">
<img src="project3/figures/fig_arch.png" width="900">
</p>

| 단계 | 구성 |
|---|---|
| 1단계 | ImageNet 사전학습 ResNet-34 인코더의 U-Net. 배경·팔·정맥 3클래스 분할과 팔오금 히트맵을 함께 예측한다. 손실은 클래스 가중 CE + 정맥 soft Dice + 0.1×팔오금 focal. |
| 2단계 | 1단계와 같은 구조의 네트워크를 **1단계 가중치로 초기화**하고 출력 헤드만 새로 둔다. 세 간호사의 모든 표시점에 σ=4 px 가우시안을 둔 히트맵을 focal 손실로 학습한다. |
| 후보 선택 | 예측 정맥을 3 px 넓힌 영역 안에서 히트맵 최댓값을 후보로 고른다(정맥 제한). |
| 혈관 방향 | 후보 주변 10 px 안, 같은 혈관 조각의 정맥 화소에 주성분 분석을 적용해 국소 축을 구한다. |

## 4. 결과

- 거리: 간호사 한 명을 제외하고, 후보에서 나머지 두 명의 표시 중 가장 가까운 점까지의 거리(1920×1080 기준 px). 세 명을 돌아가며 제외한 모든 경우를 모아 통계를 낸다. 제외된 간호사의 표시로 같은 값을 구한 것이 '간호사 간' 기준이다.
- Hit@r: 거리가 r px 이내인 비율. 정맥 위: 후보가 정답 정맥에서 2 px(512 해상도) 이내인 비율.
- 방향: 같은 지점에서 정답 마스크로 구한 국소 축과의 각도 차.

**Table 1. 1단계 정맥 분할 (테스트 664장, 논문 Table 1과 같은 구성)**

Dice·IoU는 테스트 전체 화소를 합산해 계산한 전역 값이다(제안 U-Net의 영상별 평균 Dice는 0.601). 팔오금 오차는 중앙값(1920×1080 기준 px)이고, 512 해상도 정수 격자 거리여서 여러 모델이 같은 값으로 양자화된다. 간호사 일치는 간호사 표시 다각형 화소 중 예측 정맥 안에 들어가는 비율(382장)이다.

| 설정 | 정맥 Dice | 정맥 IoU | 팔 Dice | 팔오금 오차 | 간호사 일치 |
|---|:---:|:---:|:---:|:---:|:---:|
| U-Net (제안) | 0.673 | 0.508 | 0.958 | 12 | 82.9% |
| UNet++ 디코더 | **0.683** | **0.519** | **0.960** | 12 | 83.2% |
| Dice 손실 제외 | 0.609 | 0.438 | 0.951 | 12 | 83.1% |
| 기하 증강 제외 | 0.666 | 0.499 | 0.925 | 14 | 80.3% |
| 사전학습 제외 | 0.637 | 0.467 | 0.950 | 12 | 84.9% |
| 정답 마스크 (참고) | - | - | - | - | 73.3% |

**Table 2. 채혈 후보 위치 (간호사 표시 382장, 5-fold 교차검증)**

| 방법 | 중앙 거리 | 평균 거리 | Hit@30 | Hit@60 | 정맥 위 |
|---|:---:|:---:|:---:|:---:|:---:|
| 간호사 간 (참고) | 15.7 | 27.2 | 70.9% | 87.7% | 83.6% |
| 팔오금 좌표 | 24.9 | 31.6 | 59.5% | 88.8% | 33.2% |
| 규칙 (예측 정맥 두께 × 팔오금 근접도 최대점) | 14.5 | 28.7 | 70.7% | 86.1% | 86.4% |
| 히트맵 기본 구성 (ResNet-18, 영상) + 정맥 제한 | 7.8 | 21.1 | 80.1% | 89.4% | 87.4% |
| 히트맵 (영상 + 1단계 출력 입력) + 정맥 제한 | 9.9 | 22.4 | 78.3% | 88.6% | 85.6% |
| 히트맵 (ResNet-34, ImageNet 초기화) + 정맥 제한 | 8.4 | 21.3 | 80.5% | 89.4% | 88.2% |
| **제안: 히트맵 (ResNet-34, 분할 초기화) + 정맥 제한** | 8.0 | **20.0** | **82.4%** | **90.2%** | **88.5%** |

제안 방법과 기본 구성의 Hit@30 차이에 대한 이미지 단위 쌍체 부트스트랩 95% 신뢰구간은 [−0.3%p, +4.8%p]로 0을 포함하므로, 개선 폭은 통계적으로 확정되지 않았다. 정맥 제한은 히트맵만 쓸 때보다 평균 거리를 약간 늘리지만(19.6 → 20.0 px) 후보가 정맥 위에 오는 비율을 높인다(88.0% → 88.5%).

**Table 3. 국소 혈관 축 오차 (도)**

| 평가 지점 | 축 | 중앙값 | 평균 | 15° 이내 | 30° 이내 |
|---|---|:---:|:---:|:---:|:---:|
| 간호사 표시 지점 | 예측 정맥 국소 축 | **4.3** | **9.0** | **83.7%** | **93.3%** |
| 간호사 표시 지점 | 팔 주축 | 13.2 | 16.8 | 54.3% | 85.0% |
| 제안 후보 지점 | 예측 정맥 국소 축 | 4.8 | 9.1 | 82.2% | 94.1% |

<p align="center">
<img src="project3/figures/fig_qualitative.png" width="800"><br>
후보 주변 확대 예. 왼쪽부터 입력, 정답 정맥(빨강)과 세 간호사 표시, 예측 정맥(초록), 후보 히트맵과 후보(흰 점) 및 국소 축
</p>

<p align="center">
<img src="project3/figures/fig_cdf.png" width="500"><br>
후보에서 나머지 간호사 표시까지 거리의 누적 분포
</p>

## 5. 학습된 가중치로 결과 재현 (다운로드 제외 약 6분)

```bash
git clone https://github.com/Im-Jongseok/2026-2-ai-tp3-21011615.git
cd 2026-2-ai-tp3-21011615
pip install -r requirements.txt

python project3/download_data.py        # CUBITAL 영상·마스크와 간호사 표시 → data/
python project3/download_weights.py     # 학습된 가중치·2단계 예측 (약 840 MB) → project3/outputs/

cd project3
python prepare_val.py                   # 간호사 표시 영상 복원·대응 → 382/384장 일치
python eval_seg.py --write              # Table 1: 1단계 가중치로 테스트 664장 지표 재계산
STAGE1=unetpp PROP_TAG=img_seginit python evaluate.py > /dev/null && cp outputs/results.json outputs/results_unetpp_seginit.json
PROP_TAG=img_seginit python evaluate.py > outputs/evaluate_stdout.txt   # Table 1~3, Fig. 3·4
python make_fig_pipeline.py && python make_fig_arch.py                  # Fig. 1·2
python compare_results.py               # 논문 수치(results_reference.json)와 재실행 값 비교
```

`compare_results.py`는 Table 1~3의 모든 항목을 `논문 / 재실행 / 차이`로 출력한다(`--brief`는 본문에 쓴 항목만). 이 절차를 확인한 결과는 다음과 같다.

| 환경 | 결과 |
|---|---|
| 새로 클론한 저장소, Apple M3 Pro (MPS) | 110개 항목(1단계 UNet++ 설정 9개 포함) 최대 절대 차이 0.000011, 그림 4장 재생성. 평가 단계 약 5분 30초 |
| Kaggle 노트북 버전 3 (GPU T4) | Table 1~3의 101개 항목 최대 절대 차이 0.0001 미만, 실행 약 11분 30초 |
| Kaggle 노트북 버전 9 (CPU, 현재 공개 버전) | 110개 항목 최대 절대 차이 0.000011, 실행 약 2시간 8분. 마지막 셀이 데이터·가중치를 지워 Output은 약 4 MB |

다운로드 크기는 데이터 약 2.1 GB, 가중치 약 840 MB이다.

Kaggle에서는 노트북을 열고 **Copy & Edit → Run All**만 하면 같은 과정이 실행된다(`MODE = "eval"`, Internet on). 코드는 GPU 1장만 쓰므로 GPU T4 하나면 충분하고, GPU 없이 CPU로도 실행된다(더 느림).

## 6. 처음부터 다시 학습 (약 8시간 이상)

```bash
cd project3
python prepare_val.py
python train_seg.py --name full --epochs 30
python train_seg.py --name no_pretrain --no_pretrain --epochs 30     # Ablation: 사전학습 제외
python train_seg.py --name no_dice --no_dice --epochs 30             # Ablation: Dice 손실 제외
python train_seg.py --name no_geo --no_geo --epochs 30               # Ablation: 기하 증강 제외
python train_seg.py --name unetpp --arch unetpp --epochs 30          # 구조 개선: UNet++ 디코더
python train_cand.py --inputs img                                    # 기본 구성 (R18, 영상만)
python train_cand.py --inputs img_seg                                # 1단계 출력을 입력 채널로 결합
python train_cand.py --inputs img --encoder resnet34 --init imagenet --tag img_r34   # R34 대조군
python train_cand.py --inputs img --init seg --seg full --tag img_seginit            # 최종 제안 (분할 초기화)
# 이후 5절의 eval_seg.py 부터 같다
```

학습은 모두 시드 0으로 고정했다(2단계는 fold 번호를 시드로 쓴다). 다만 장치와 라이브러리 버전에 따라 GPU 연산 순서가 달라져 재학습 수치가 조금 다를 수 있다. 학습 로그 기준 전체 학습 시간은 약 9.4시간(1단계 5종 4.8시간, 2단계 4종 4.6시간)이다. Kaggle 노트북의 `MODE = "train"`은 세션 제한(12시간)에 가까우므로, 전체 재학습은 로컬·서버에서 하거나 단계별로 나누어 실행하는 것을 권장한다.

## 7. 코드 구성

```
.
├── README.md
├── requirements.txt              실험에 사용한 패키지 버전
├── output/paper/                 논문 PDF
├── data/                         (download_data.py 가 만듦, 저장소에는 없음)
└── project3/
    ├── common.py                 공통 모듈: 경로, 데이터 로딩·분할, 증강, 모델, 손실, 지표
    ├── kfont.py                  그림 속 한글 글꼴 설정
    ├── download_data.py          CUBITAL 데이터 다운로드
    ├── download_weights.py       학습된 가중치·2단계 예측 다운로드 (GitHub Release)
    ├── prepare_val.py            [1] 간호사 검증 세트 복원과 데이터셋 영상 대응
    ├── train_seg.py              [2] 1단계 학습: 정맥 분할 + 팔오금 히트맵
    ├── train_cand.py             [3] 2단계 학습: 채혈 후보 히트맵 (참가자 단위 5-fold 교차검증)
    ├── eval_seg.py               [4] 1단계 가중치로 테스트 지표 재계산 (Table 1)
    ├── evaluate.py               [5] 전체 평가: Table 1~3, Fig. 3·4 → outputs/results.json
    ├── make_fig_pipeline.py      [6] Fig. 1 방법 흐름 그림
    ├── make_fig_arch.py          [6] Fig. 2 네트워크 구조 그림
    ├── compare_results.py        [7] 논문 수치와 재실행 결과 비교
    ├── project3_venipuncture.ipynb  Kaggle 노트북 (위 스크립트를 순서대로 실행)
    ├── outputs/                  학습 기록(seg_*.json, cand_*.json, log_*.txt), 논문 기준 결과(results_reference.json)
    ├── figures/                  논문 그림 4장
    └── tools/                    보고서·노트북 생성용 (재현에는 필요 없음)
        ├── make_notebook.py      스크립트를 %%writefile 셀로 묶어 Kaggle 노트북 생성
        ├── build_paper.py        outputs/*.json 수치로 논문 docx 생성 (수업 KROC 샘플 docx 필요, 저장소에는 없음)
        └── paper_docx.py         샘플 docx의 서식을 복사하는 docx 작성 도우미
```

### 파일별 설명

| 파일 | 내용 | 입력 → 출력 |
|---|---|---|
| `common.py` | 512×512 레터박스 중 영상이 있는 112~399행(288×512)만 읽는다. `person_split()`은 간호사 표시 영상 382장의 참가자 332명을 모두 테스트(664장)로 고정하고, 나머지 참가자를 학습 90%(1,216장)·검증 10%(136장)로 나눈다(시드 0). 증강(±180°/±20° 회전, 0.55~1.3배 축척, 이동, 좌우 반전, 밝기·대비·흐림·잡음), `make_seg_model()`(smp U-Net/UNet++, 출력 4채널, 히트맵 bias -4.6 초기화), focal·soft Dice 손실, 좌우 반전 TTA 예측 `predict_seg()`이 들어 있다. | – |
| `prepare_val.py` | 간호사별 색 점이 찍힌 PNG 세 장에서 점 화소를 제외한 중앙값으로 원본을 복원한다. 데이터셋 2,016장과 엣지 기반 정규화 상관으로 비교해 같은 영상을 찾는다(382/384장 일치, 최고 상관 중앙값 0.998). | `data/validation` → `outputs/val_gray.npy`, `val_points.json`, `val_match.npy`, `val_prep_stats.json` |
| `train_seg.py` | 1단계 학습. 손실은 클래스 가중 CE(정맥 3) + 정맥 soft Dice + 0.1×팔오금 focal이다. AdamW 5e-4, OneCycle, 배치 8, 30 epoch으로 학습하고, 검증 정맥 Dice가 가장 높은 epoch을 저장한다. 끝나면 테스트 664장을 평가한다. | → `outputs/seg_<name>.pt`, `seg_<name>.json`, 표준 출력 로그 |
| `train_cand.py` | 2단계 학습. 정답은 세 간호사의 모든 표시점에 둔 σ=4 px 가우시안이다. `GroupKFold(5)`로 참가자가 fold에 섞이지 않게 하고, 각 영상은 자신을 학습하지 않은 fold의 모델로 예측한다. | `seg_<seg>.pt` → `outputs/cand_oof_<tag>.npz`, `cand_<tag>.json` |
| `eval_seg.py` | 저장된 1단계 가중치로 테스트 지표를 다시 계산해 학습 때 값과 나란히 출력한다. `--write`를 주면 `seg_<name>.json`에 기록한다. | `seg_<name>.pt` → 표준 출력, `seg_<name>.json` |
| `evaluate.py` | (1) Table 1: 분할 지표, 간호사 일치율, 예측 면적 비. (2) Table 2: 간호사 한 명을 빼고 나머지 두 명과 비교하는 후보 거리, Hit@30/60, 정맥 위 비율, 이미지 단위 쌍체 부트스트랩. (3) Table 3: 국소 축 오차. (4) Fig. 3·4. `STAGE1`(정맥 제한·방향에 쓸 1단계 모델), `PROP_TAG`(제안 후보 히트맵) 환경 변수로 설정을 고른다. | `seg_*`, `cand_oof_*` → `outputs/results.json`, `figures/fig_cdf.png`, `fig_qualitative.png` |
| `make_fig_pipeline.py` | 예시 영상 한 장의 입력·정맥 확률·팔오금·후보 히트맵·출력 패널 | → `figures/fig_pipeline.png` |
| `make_fig_arch.py` | ResNet-34 U-Net 구조, 두 출력 헤드, 2단계 초기화와 추론 규칙. 데이터가 필요 없다. | → `figures/fig_arch.png` |
| `compare_results.py` | `results_reference.json`과 `results.json`의 Table 1~3 항목을 나란히 출력한다. | → 표준 출력 |

## 8. 실행 환경

- 실험: Python 3.14, PyTorch 2.15, segmentation-models-pytorch 0.6.0 (버전은 `requirements.txt`). 기본 실험은 Apple M3 Pro(MPS), 구조 개선 실험(UNet++, R34 대조군, 분할 초기화)은 NVIDIA DGX Spark(CUDA)에서 학습했다.
- 장치는 MPS → CUDA → CPU 순서로 자동 선택한다(`common.device()`). CPU에서도 평가는 돌지만 느리다.
- Kaggle: GPU T4 x2, Internet on. 기본 이미지의 PyTorch에 `segmentation-models-pytorch==0.6.0`, `gdown`, 한글 글꼴(`fonts-nanum`)만 설치한다.

## 9. 알려진 문제

논문 결과를 만든 코드를 그대로 두기 위해 아래 두 문제는 코드에서 고치지 않았다. 재학습할 때는 수정하는 것을 권장하며, 수정하면 2단계 수치가 논문과 달라질 수 있다.

1. **2단계 광학 증강이 첫 채널에만 적용됨** (`train_cand.py`의 `inp[..., 0] = photometric(inp[..., 0])`). `--inputs img`는 같은 영상을 3채널로 복제하므로 나머지 두 채널은 증강되지 않은 원본으로 남는다. 따라서 Table 2의 `img`와 `img_seg` 비교에서 광학 증강 조건이 같지 않다. 수정하려면 증강한 영상을 세 채널에 다시 복제한다.
2. **히트맵 양성 화소 판정** (`common.py`의 `gaussian_map`, `focal_heatmap_loss`). 실수 좌표에 가우시안을 두고 `gt >= 0.99`를 양성으로 보므로, 2단계(σ=4)에서 표시점이 화소 사이에 놓이면 양성 화소가 하나도 없는 경우가 생기고(약 9%), 1단계(σ=6)에서는 한 점에 양성 화소가 여러 개 생긴다. CenterNet 원안처럼 좌표를 정수 화소로 반올림하고 `gt == 1`을 양성으로 쓰는 것이 정확하다.

**두 문제를 고친 2단계 재학습 결과.** 제출 후 2단계 4개 설정만 위 두 수정을 넣어 다시 학습하고(DGX Spark, 시드와 나머지 설정은 동일), 같은 `evaluate.py`로 평가하였다. 1단계는 다시 학습하지 않았으므로 Table 1, Table 2의 비교 방법과 간호사 간 기준, 간호사 표시 지점의 Table 3은 바뀌지 않는다. 아래 표는 Table 2의 정맥 제한 적용 결과이다(거리는 1920×1080 기준 px).

| 설정 | 중앙 거리 | 평균 거리 | Hit@30 | 정맥 위 |
|---|---|---|---|---|
| 제안: 이미지, R34 분할 초기화 | 8.0 → 8.1 | 20.0 → 19.6 | 82.4% → 82.9% | 88.5% → 89.3% |
| 이미지, R34 ImageNet 초기화 | 8.4 → 8.0 | 21.3 → 20.3 | 80.5% → 80.5% | 88.2% → 87.2% |
| 이미지, R18 (기본 구성) | 7.8 → 7.9 | 21.1 → 21.1 | 80.1% → 80.3% | 87.4% → 87.4% |
| 이미지+분할 출력, R18 | 9.9 → 9.5 | 22.4 → 21.7 | 78.3% → 78.2% | 85.6% → 86.4% |

네 설정의 순위와 논문의 결론(분할 가중치 초기화가 가장 좋고, 분할 출력을 입력에 넣으면 나빠짐)은 그대로였다. 제안 설정과 기본 구성의 Hit@30 차이는 2.3%p에서 2.6%p로 조금 커졌지만, 부트스트랩 95% 신뢰구간이 [0.0, 5.4]%p로 하한이 0이라 여전히 통계적으로 확정되지는 않는다. 제안 후보 지점의 국소 축 오차 중앙값은 4.8°로 같았다. 이 재학습의 fold 밖 예측은 저장소와 Release에 포함하지 않았다. 사용한 수정은 `train_cand.py`의 다음 두 줄이다.

```python
inp[..., 0] = photometric(inp[..., 0])
if a.inputs == "img":                      # 증강한 영상을 세 채널에 다시 복제
    inp[..., 1] = inp[..., 0]; inp[..., 2] = inp[..., 0]
...
hm = gaussian_map(np.round(p), a.sigma)    # 중심을 화소에 맞춰 점마다 양성 화소 1개
```

또한 `results.json`의 Table 3 표본 수가 전체 표시점보다 적은 것은, 가장 가까운 정맥 화소가 정답 정맥 4 px·예측 정맥 6 px(512 해상도)보다 멀거나, 그 화소의 혈관 조각이 반경 10 px 안에 5화소 미만인 지점을 방향 평가에서 제외하기 때문이다(`evaluate.py`의 `local_axis`).

## 10. 데이터 출처와 라이선스

- CUBITAL: E. Salcedo and P. Peñaloza, "Edge AI-based vein detector for efficient venipuncture in the antecubital fossa," MICAI 2023. MIT License. 데이터는 저장소에 포함하지 않고 `download_data.py`로 원 배포처에서 받는다.
- 이 저장소의 코드는 수업 과제로 작성했다.
