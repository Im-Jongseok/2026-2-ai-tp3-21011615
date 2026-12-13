# 텀 프로젝트 3 · 로봇 채혈을 위한 근적외선 팔 영상 기반 정맥 분할과 채혈 후보 위치·방향 추정

[2026-2][AI] 인공지능 텀 프로젝트 3 (사회문제 해결형 자유주제) · 세종대학교 컴퓨터공학과 21011615 이종석

| | 링크 |
|---|---|
| 논문 (KROC 양식, 4쪽) | [`output/paper/[2026-2][AI]_텀프로젝트3_21011615_이종석.pdf`](output/paper/) |
| Kaggle 노트북 | https://www.kaggle.com/code/imjongseok/2026-2-ai-tp3-21011615 |
| 학습된 가중치 | 이 저장소의 [Release v1.0](https://github.com/Im-Jongseok/2026-2-ai-tp3-21011615/releases/tag/v1.0) (Kaggle 데이터셋 `imjongseok/2026-2-ai-tp3-21011615-weights`와 같은 파일) |

## 1. 개요

공개 데이터셋 [CUBITAL](https://github.com/EdwinTSalcedo/CUBITAL)의 근적외선 팔 영상 한 장에서 다음 세 가지를 출력한다.

1. **정맥 분할**: 1단계 U-Net(ResNet-34 인코더)이 배경·팔·정맥 분할과 팔오금 히트맵을 함께 예측한다.
2. **채혈 후보 위치**: 2단계 U-Net이 세 간호사의 채혈 위치 표시로 학습한 후보 히트맵을 예측한다. 예측 정맥을 3 px 넓힌 영역 안의 최댓값을 후보로 고른다(정맥 제한).
3. **후보 지점의 혈관 방향**: 후보 주변 10 px 안, 같은 혈관 조각의 정맥 화소에 주성분 분석을 적용해 국소 축을 구한다.

최종 설정에서는 2단계 네트워크를 1단계와 같은 구조로 만들고, 1단계 가중치로 초기화한 뒤 출력 헤드만 새로 둔다(분할 초기화).

## 2. 빠른 재현: 학습된 가중치로 논문 수치 확인 (다운로드 제외 약 6분)

```bash
git clone https://github.com/Im-Jongseok/2026-2-ai-tp3-21011615.git
cd 2026-2-ai-tp3-21011615
pip install -r requirements.txt

python project3/download_data.py        # CUBITAL 영상·마스크와 간호사 표시 → data/
python project3/download_weights.py     # 학습된 가중치·2단계 예측 (약 800 MB) → project3/outputs/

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
| 새로 클론한 저장소, Apple M3 Pro (MPS) | 101개 항목 최대 절대 차이 0.000011, 그림 4장 재생성. 평가 단계 약 5분 30초 |
| Kaggle 노트북 (GPU T4) | 같은 101개 항목에서 최대 차이 0.0001 수준(반올림 차이) |

다운로드 크기는 데이터 약 2.1 GB, 가중치 약 840 MB이다.

Kaggle에서는 노트북을 열고 **Copy & Edit → Run All**만 하면 같은 과정이 실행된다(`MODE = "eval"`, GPU T4, Internet on).

## 3. 전체 재학습 (약 8시간 이상)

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
# 이후 2절의 eval_seg.py 부터 같다
```

학습은 모두 시드 0으로 고정했다(2단계는 fold 번호를 시드로 쓴다). 다만 장치와 라이브러리 버전에 따라 GPU 연산 순서가 달라져 재학습 수치가 조금 다를 수 있다. Kaggle 노트북에서는 `MODE = "train"`으로 바꾸면 된다.

## 4. 파일 구성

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

## 5. 환경

- 실험: Python 3.14, PyTorch 2.15, segmentation-models-pytorch 0.6.0 (버전은 `requirements.txt`). 기본 실험은 Apple M3 Pro(MPS), 구조 개선 실험(UNet++, R34 대조군, 분할 초기화)은 NVIDIA DGX Spark(CUDA)에서 학습했다.
- 장치는 MPS → CUDA → CPU 순서로 자동 선택한다(`common.device()`). CPU에서도 평가는 돌지만 느리다.
- Kaggle: GPU T4 x2, Internet on. 기본 이미지의 PyTorch에 `segmentation-models-pytorch==0.6.0`, `gdown`, 한글 글꼴(`fonts-nanum`)만 설치한다.

## 6. 기대 결과 (논문 수치)

| 항목 | 값 | 위치 |
|---|---|---|
| 정맥 Dice / IoU (U-Net, 테스트 664장) | 0.673 / 0.508 | Table 1, `results.json → segmentation[name=full]` |
| UNet++ 정맥 Dice / IoU | 0.683 / 0.519 | Table 1 |
| 후보 중앙 거리 / 평균 거리 (제안) | 8.0 px / 20.0 px | Table 2, `localization["Heatmap (image, R34 seg init) + vein gating"]` |
| Hit@30 / Hit@60 / 정맥 위 (제안) | 82.4% / 90.2% / 88.5% | Table 2 |
| Hit@30 (R18 기본 구성 + 정맥 제한) | 80.1% | Table 2 |
| 간호사 간 중앙 거리 | 15.7 px | Table 2 |
| 국소 축 오차 중앙값 (간호사 표시 지점) | 4.3° | Table 3, `direction_at_nurse_points.vein_axis` |

거리는 1920×1080 원본 기준 화소이다. 2단계 결과는 5-fold 교차검증의 fold 밖 예측이다.

## 7. 데이터와 라이선스

- CUBITAL: E. Salcedo and P. Peñaloza, "Edge AI-based vein detector for efficient venipuncture in the antecubital fossa," MICAI 2023. MIT License. 데이터는 저장소에 포함하지 않고 `download_data.py`로 원 배포처에서 받는다.
- 이 저장소의 코드는 수업 과제로 작성했다.
