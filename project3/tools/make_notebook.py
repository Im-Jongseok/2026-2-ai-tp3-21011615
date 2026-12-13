"""Kaggle 제출 노트북 생성: project3/*.py 를 %%writefile 셀로 그대로 담고 실행 순서대로 셀을 구성한다.

MODE = "eval"  : 학습된 가중치(Kaggle 데이터셋)로 평가만 다시 실행해 논문 수치와 비교 (T4 약 15분)
MODE = "train" : 1·2단계를 모두 다시 학습한 뒤 평가 (기존 환경 기준 약 8시간)

    python tools/make_notebook.py      # → project3/project3_venipuncture.ipynb
"""
import base64, json, os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project3/
OUTD = os.path.join(HERE, "outputs")
DATASET = "imjongseok/2026-2-ai-tp3-21011615-weights"
GITHUB = "https://github.com/Im-Jongseok/2026-2-ai-tp3-21011615"


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
def wf(name): return code(f"%%writefile project3/{name}\n" + open(os.path.join(HERE, name), encoding="utf8").read())
def when(mode, s):  # MODE가 mode일 때만 실행
    return code(f'if MODE == "{mode}":\n' + "\n".join("    " + l if l.strip() else l for l in s.splitlines()))


cells = [
    md("# 텀 프로젝트 3 · 로봇 채혈을 위한 근적외선 팔 영상 기반 정맥 분할과 채혈 후보 위치·방향 추정\n\n"
       "사회문제 해결형 자유주제. 21011615 이종석\n\n"
       "**구성**\n"
       "1. 환경 설치와 CUBITAL 데이터 다운로드 (MIT License, Google Drive)\n"
       "2. 간호사 검증 세트 복원과 데이터셋 영상 대응 (`prepare_val.py`)\n"
       "3. 1단계: 정맥 분할 + 팔오금 히트맵 U-Net, Ablation, UNet++ (`train_seg.py`)\n"
       "4. 2단계: 채혈 후보 히트맵, 참가자 단위 5-fold 교차검증 (`train_cand.py`)\n"
       "5. 평가: 1단계 재평가(`eval_seg.py`), Table 1~3과 그림(`evaluate.py`, `make_fig_*.py`)\n"
       "6. 논문 수치와 재계산 값 비교\n\n"
       f"코드 저장소(README에 파일별 설명): {GITHUB}\n\n"
       "**실행 모드** (아래 `MODE`)\n"
       "- `\"eval\"`(기본): 학습된 가중치와 2단계 fold 밖 예측을 데이터셋 "
       f"[`{DATASET}`](https://www.kaggle.com/datasets/{DATASET})에서 불러와 평가만 다시 실행한다. GPU T4 기준 약 12분.\n"
       "- `\"train\"`: 1단계 5개, 2단계 4종(각 5-fold)을 모두 다시 학습한다. 학습 로그 기준 약 9.4시간이라 Kaggle 세션 제한(12시간)에 가까우므로, "
       "전체 재학습은 로컬·서버에서 하거나 단계별로 나누어 실행하는 것을 권장한다.\n\n"
       "**환경**: Internet on. 코드는 GPU 1장만 쓰므로 GPU T4 하나면 충분하고, GPU가 없으면 CPU로 실행된다(평가가 더 오래 걸림). 기본 이미지의 PyTorch에 `segmentation-models-pytorch==0.6.0`, `gdown`, 한글 글꼴만 설치한다. "
       "실험은 Python 3.14 / PyTorch 2.15 (기본 실험 Apple M3 Pro, 구조 개선 실험 NVIDIA DGX Spark)에서 수행했다. "
       "모든 학습은 시드 0으로 고정했지만 장치에 따라 GPU 연산 순서가 달라 재학습 수치는 조금 다를 수 있다."),
    code('MODE = "eval"  # "eval": 학습된 가중치로 평가만 재실행 / "train": 전체 재학습'),
    code("!pip -q install segmentation-models-pytorch==0.6.0 gdown\n"
         "!apt-get -qq install -y fonts-nanum > /dev/null  # 그림 속 한글\n"
         "!mkdir -p project3/outputs data/cubital data/validation\n"
         "import platform, torch, segmentation_models_pytorch as smp, numpy, cv2\n"
         "print('python', platform.python_version(), '| torch', torch.__version__, '| smp', smp.__version__,\n"
         "      '| numpy', numpy.__version__, '| opencv', cv2.__version__,\n"
         "      '| GPU', torch.cuda.get_device_name() if torch.cuda.is_available() else 'none')"),
    code("# CUBITAL (Salcedo & Peñaloza, MICAI 2023) – https://github.com/EdwinTSalcedo/CUBITAL\n"
         "!gdown -q 1-3M8C5L0zB3YdFvwDz4A7hj5jkdqO8by -O data/cubital/square_final_dataset512x512.zip\n"
         "!cd data/cubital && unzip -q -o square_final_dataset512x512.zip > /dev/null\n"
         "# 간호사 3인의 채혈 지점 표시 (validation folder)\n"
         "!gdown -q 1HP_Nr18zNt8DMLu_GeSnY2oNic_pW5kB -O data/validation/validation_annotations.json\n"
         "!gdown -q 1DgSUtjmm5oxt9bZqwbhcEwurZNGOlzmY -O data/validation/validation_aleyda.zip\n"
         "!gdown -q 1s86MGd-Mn1wGQjv2ZUoPbXq8jhQXflen -O data/validation/validation_danithsa.zip\n"
         "!gdown -q 1DvwUp92k1SmuDOxk7C5xmTKktIwIK-mQ -O data/validation/validation_paula.zip"),
    md("## 공통 코드\n`common.py`: 경로, 288×512 영역 로딩, 참가자 단위 분할(간호사 표시 영상의 참가자는 모두 테스트), "
       "증강, 모델(smp U-Net/UNet++), 손실(CE·soft Dice·focal), 지표, 좌우 반전 TTA 예측. `kfont.py`: 그림 속 한글 글꼴."),
    wf("common.py"), wf("kfont.py"),
    md("## 간호사 검증 세트 준비\n공개 자료에는 간호사가 점을 찍은 PNG만 있으므로, 세 간호사 사본에서 색 점 화소를 제외한 중앙값으로 원본을 복원한다. "
       "복원 영상을 데이터셋 2,016장과 엣지 기반 정규화 상관으로 대응시킨 결과 382장이 데이터셋 영상과 같았다. "
       "따라서 이 참가자들을 테스트 세트로 고정해 학습-평가 누수를 막는다."),
    wf("prepare_val.py"), code("!cd project3 && python prepare_val.py"),
    md("## 1단계: 멀티태스크 U-Net (정맥 분할 + 팔오금 히트맵)\n"
       "손실 = 클래스 가중 CE(정맥 3) + 정맥 soft Dice + 0.1×팔오금 focal. AdamW 5e-4, OneCycle, 배치 8, 30 epoch, 검증 정맥 Dice 최고 epoch 저장."),
    wf("train_seg.py"),
    when("train", "!cd project3 && python train_seg.py --name full --epochs 30\n"
         "# Ablation\n!cd project3 && python train_seg.py --name no_pretrain --no_pretrain --epochs 30\n"
         "!cd project3 && python train_seg.py --name no_dice --no_dice --epochs 30\n"
         "!cd project3 && python train_seg.py --name no_geo --no_geo --epochs 30\n"
         "# 구조 개선 실험: UNet++ 디코더\n!cd project3 && python train_seg.py --name unetpp --arch unetpp --epochs 30"),
    md("## 2단계: 채혈 후보 히트맵 (참가자 단위 5-fold 교차검증)\n"
       "정답은 세 간호사의 모든 표시점에 둔 σ=4 px 가우시안. 각 영상은 자신을 학습하지 않은 fold의 모델로 예측한다."),
    wf("train_cand.py"),
    when("train", "!cd project3 && python train_cand.py --inputs img_seg\n!cd project3 && python train_cand.py --inputs img\n"
         "# 구조 개선 실험: ResNet-34 (ImageNet 초기화) / 1단계 가중치 초기화(최종 제안 설정)\n"
         "!cd project3 && python train_cand.py --inputs img --encoder resnet34 --init imagenet --tag img_r34\n"
         "!cd project3 && python train_cand.py --inputs img --init seg --seg full --tag img_seginit"),
    md("## 학습된 가중치 불러오기 (`MODE = \"eval\"`)\n"
       f"노트북 Input에 연결된 데이터셋 `{DATASET}`에서 1단계 가중치·학습 기록(`seg_*`)과 "
       "2단계 fold 밖 예측(`cand_oof_*`), 논문 수치(`results_reference.json`)를 `project3/outputs`로 복사한다."),
    when("eval", "import glob, os, shutil\n"
         "src = sorted(glob.glob('/kaggle/input/**/seg_full.pt', recursive=True))\n"
         "if src:  # Kaggle 데이터셋이 Input에 연결된 경우\n"
         "    src = os.path.dirname(src[0])\n"
         "    for f in sorted(os.listdir(src)):\n"
         "        shutil.copy(os.path.join(src, f), 'project3/outputs')\n"
         "    print(src, '->', len(os.listdir(src)), 'files')\n"
         "else:  # 데이터셋이 없으면 GitHub 저장소의 학습 기록과 Release 가중치를 받는다\n"
         f"    !rm -rf repo && git clone -q --depth 1 {GITHUB}.git repo\n"
         "    !cp repo/project3/outputs/* project3/outputs/ && cp repo/project3/download_weights.py project3/\n"
         "    !cd project3 && python download_weights.py"),
    md("## 평가\n`eval_seg.py`: 1단계 가중치로 테스트 664장의 지표를 다시 계산해 학습 때 값과 나란히 출력하고 `seg_*.json`에 기록한다. "
       "`evaluate.py`: Table 1(분할), Table 2(후보 위치, leave-one-nurse-out), Table 3(국소 축 오차)과 Fig. 3·4를 만든다."),
    wf("eval_seg.py"), code("!cd project3 && python eval_seg.py --write"),
    wf("evaluate.py"),
    code("# UNet++ 마스크로 정맥 제한·방향을 계산한 비교 (결과 사본 저장)\n"
         "!cd project3 && STAGE1=unetpp PROP_TAG=img_seginit python evaluate.py > /dev/null && cp outputs/results.json outputs/results_unetpp_seginit.json\n"
         "# 최종 제안 설정: U-Net 1단계 + 분할 초기화 2단계\n!cd project3 && PROP_TAG=img_seginit python evaluate.py > outputs/evaluate_stdout.txt && echo evaluate done"),
    wf("make_fig_pipeline.py"), code("!cd project3 && python make_fig_pipeline.py"),
    wf("make_fig_arch.py"), code("!cd project3 && python make_fig_arch.py"),
    code("from IPython.display import Image, display\nfor f in ['fig_pipeline', 'fig_arch', 'fig_cdf', 'fig_qualitative']:\n"
         "    display(Image(f'project3/figures/{f}.png'))"),
    md("## 논문 수치와 비교\n`compare_results.py`: `results_reference.json`(논문 작성에 쓴 결과)과 이번 실행의 `results.json`을 "
       "Table 1~3 항목별로 나란히 보인다. 거리는 1920×1080 기준 px, 비율은 0~1이다."),
    code("# 논문 기준 결과 파일 (train 모드에서도 비교할 수 있도록 데이터셋 또는 GitHub에서 가져온다)\n"
         "import glob, os, shutil\n"
         "for f in ['results_reference.json', 'results_unetpp_seginit_reference.json']:\n"
         "    dst = f'project3/outputs/{f}'\n"
         "    if not os.path.exists(dst):\n"
         "        src = glob.glob(f'/kaggle/input/**/{f}', recursive=True)\n"
         "        if src:\n"
         "            shutil.copy(src[0], dst)\n"
         "        else:\n"
         f"            !curl -sfL -o {{dst}} {GITHUB.replace('github.com', 'raw.githubusercontent.com')}/main/project3/outputs/{{f}}\n"
         "    print(f, os.path.exists(dst))"),
    wf("compare_results.py"), code("!cd project3 && python compare_results.py"),
    md("## 정리\n받은 데이터와 복사한 가중치를 지워 노트북 Output에는 결과 JSON·로그·그림만 남긴다."),
    code("!rm -rf data repo project3/outputs/*.pt project3/outputs/*.npz project3/outputs/*.npy\n!du -sh /kaggle/working"),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
    c["source"] = c["source"].splitlines(True)
path = os.path.join(HERE, "project3_venipuncture.ipynb")
json.dump(nb, open(path, "w", encoding="utf8"), ensure_ascii=False, indent=1)
print("wrote", path)
