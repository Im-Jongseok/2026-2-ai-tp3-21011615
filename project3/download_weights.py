"""학습된 가중치와 2단계 fold 밖 예측을 GitHub Release 에서 받아 project3/outputs/ 에 둔다.

    python project3/download_weights.py

받는 파일 (약 800 MB):
  seg_{full,no_dice,no_geo,no_pretrain,unetpp}.pt          1단계 분할 가중치 (Table 1)
  cand_oof_{img,img_seg,img_r34,img_seginit}.npz          2단계 후보 히트맵, 5-fold 교차검증 fold 밖 예측 (Table 2·3)
학습 기록(seg_*.json, cand_*.json, log_*.txt)과 논문 기준 결과(results_reference.json)는 저장소에 들어 있다.
같은 파일이 Kaggle 데이터셋 imjongseok/2026-2-ai-tp3-21011615-weights 에도 있다.
"""
import os, sys, urllib.request

REPO = "Im-Jongseok/2026-2-ai-tp3-21011615"
TAG = "v1.0"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
FILES = [f"seg_{n}.pt" for n in ("full", "no_dice", "no_geo", "no_pretrain", "unetpp")] + \
        [f"cand_oof_{t}.npz" for t in ("img", "img_seg", "img_r34", "img_seginit")]


def fetch(name):
    dst = os.path.join(OUT, name)
    if os.path.exists(dst):
        print("exists", name); return
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"

    def hook(n, bs, total):
        if total > 0:
            sys.stdout.write(f"\r{name}: {min(n * bs, total) / 2**20:.0f}/{total / 2**20:.0f} MB"); sys.stdout.flush()
    urllib.request.urlretrieve(url, dst + ".part", hook)
    os.replace(dst + ".part", dst); print()


os.makedirs(OUT, exist_ok=True)
for f in FILES:
    fetch(f)
print("done:", OUT)
