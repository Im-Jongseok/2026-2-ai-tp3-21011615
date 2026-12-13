"""[Fig. 1] 전체 파이프라인 그림 (실제 테스트 영상 1장의 중간 출력을 썸네일로 사용).
얼굴 등 개인 식별 정보가 들어가지 않도록 팔오금 주변만 잘라 쓴다."""
import json, os
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import *
from kfont import use_korean_font

FIG = os.path.join(ROOT, "project3", "figures"); os.makedirs(FIG, exist_ok=True)
df = pd.read_csv(os.path.join(SQ, "dataset.csv"))
idx = nurse_dataset_index(); keep = [i for i, k in enumerate(idx) if k >= 0]
rows = df.iloc[[idx[i] for i in keep]].reset_index(drop=True)
X, Mgt, _ = load_rows(rows)
STAGE1 = os.environ.get("STAGE1", "full")   # 게이팅·방향·규칙에 쓰는 1단계 모델
s1 = np.load(os.path.join(OUT, f"stage1_{STAGE1}_nurse.npz")); VP, FH, AM = s1["vp"], s1["fh"], s1["am"]
HM = np.load(os.path.join(OUT, f"cand_oof_{os.environ.get("PROP_TAG", "img_seginit")}.npz"))["hm"].astype(np.float32)
res = json.load(open(os.path.join(OUT, "results.json")))
k = int(os.environ.get("PIPE_K", 40))

vein = cv2.dilate((AM[k] == 2).astype(np.uint8), np.ones((7, 7), np.uint8))
c = argmax2d(HM[k] * vein); half = 64
x0 = int(np.clip(c[0] - half, 0, W - 2 * half)); y0 = int(np.clip(c[1] - half, 0, H - 2 * half))
crop = lambda a: a[y0:y0 + 2 * half, x0:x0 + 2 * half]

ys, xs = np.nonzero(AM[k] == 2)
d = np.hypot(xs - c[0], ys - c[1]); j = np.argmin(d)
_, lab = cv2.connectedComponents((AM[k] == 2).astype(np.uint8))
sel = (lab[ys, xs] == lab[ys[j], xs[j]]) & (np.hypot(xs - xs[j], ys - ys[j]) <= 10)
P = np.c_[xs[sel], ys[sel]].astype(np.float32); P -= P.mean(0); ax_ = np.linalg.eigh(P.T @ P)[1][:, -1]

g = X[k]
out = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB).copy()
out[AM[k] == 2] = (0.45 * out[AM[k] == 2] + [0, 140, 0]).astype(np.uint8)
cc = tuple(np.round(c).astype(int)); dx, dy = 13 * ax_
cv2.line(out, (int(c[0] - dx), int(c[1] - dy)), (int(c[0] + dx), int(c[1] + dy)), (255, 60, 60), 2, cv2.LINE_AA)
cv2.circle(out, cc, 3, (255, 230, 0), -1)

panels = [("입력 영상", crop(g), "gray"), ("정맥 확률", crop(VP[k]), "magma"), ("팔오금 히트맵", crop(FH[k]), "viridis"),
          ("후보 히트맵", crop(HM[k]), "jet"), ("출력", crop(out), None)]

plt.rcParams.update({"font.size": 6.5}); use_korean_font()
fig = plt.figure(figsize=(3.4, 2.45), dpi=400)
pos = {0: (0.02, 0.53), 1: (0.36, 0.53), 2: (0.68, 0.53), 3: (0.20, 0.06), 4: (0.66, 0.06)}
sz = 0.27
for i, (title, im, cm) in enumerate(panels):
    x, y = pos[i]
    a = fig.add_axes([x, y + 0.03, sz, sz * 3.4 / 2.45])
    a.imshow(im, cmap=cm) if cm else a.imshow(im)
    a.set_xticks([]); a.set_yticks([]); a.set_title(title, fontsize=6.3, pad=1.5)
def arrow(p, q, text=None, tx=None):
    fig.add_artist(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333"))
    if text:
        fig.text(*(tx or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.03)), text, ha="center", va="bottom", fontsize=5.6, color="#222222")
arrow((0.30, 0.76), (0.355, 0.76))
arrow((0.30, 0.72), (0.355, 0.72))
fig.text(0.327, 0.80, "S1", ha="center", va="bottom", fontsize=5.6, color="#222222")
# 정맥 확률(마스크) → gating 단계로
fig.add_artist(FancyArrowPatch((0.495, 0.55), (0.565, 0.30), transform=fig.transFigure, connectionstyle="arc3,rad=0.15",
                               arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333"))
fig.text(0.585, 0.40, "정맥\n마스크", ha="left", va="center", fontsize=5.3, color="#222222")
# 원영상 → 2단계
fig.add_artist(FancyArrowPatch((0.15, 0.55), (0.20, 0.42), transform=fig.transFigure, connectionstyle="arc3,rad=0.2",
                               arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333"))
fig.text(0.075, 0.30, "S2\nU-Net (R34)\nS1 가중치\n초기화\n5-fold\n교차검증", ha="center", va="center", fontsize=5.3, color="#222222")
arrow((0.48, 0.25), (0.655, 0.25), "정맥 제한\n+ 국소 PCA", (0.565, 0.17))
fig.savefig(os.path.join(FIG, "fig_pipeline.png")); print("saved", k)
