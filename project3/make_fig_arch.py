"""[Fig. 2] 모델 구조 그림: ResNet-34 U-Net 백본(1·2단계 공통)과 두 출력 헤드, 2단계 가중치 초기화, 후처리.
채널 수와 해상도는 common.make_seg_model 이 만드는 모델(입력 3×288×512)의 실제 값이다."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from kfont import use_korean_font

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.size": 5.2}); use_korean_font()
fig = plt.figure(figsize=(3.15, 2.19), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(4.3, 74); ax.axis("off")

ENC, DEC, HEAD1, HEAD2, NOTE = "#dbe6f4", "#fbe3cf", "#d9efd9", "#f6d6d6", "#f3f3f3"
EDGE = "#333333"


def box(xc, yc, w, h, fc, text="", fs=5.2, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=fc, ec=EDGE, lw=0.5, ls=ls))
    if text:
        ax.text(xc, yc, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(p, q, ls="-", color=EDGE, rad=0.0, lw=0.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=4.5, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


wid = lambda c: {16: 5.0, 32: 6.0, 64: 7.5, 128: 9.0, 256: 10.5, 512: 12.0}[c]
BH = 5.6
Y = {"1": 66, "2": 56.5, "4": 47, "8": 37.5, "16": 28, "32": 17}   # 해상도 1/s 단계별 y
XE, XD = 18.5, 45

# 해상도 눈금
for s, y in Y.items():
    ax.text(0.5, y, "1/1" if s == "1" else f"1/{s}", ha="left", va="center", fontsize=4.2, color="#666666")

# 입력과 인코더
box(XE, Y["1"], 15, BH, "white", "입력 영상\n3×288×512", fs=4.7)
enc = [("2", "conv1", 64), ("4", "layer1", 64), ("8", "layer2", 128), ("16", "layer3", 256), ("32", "layer4", 512)]
prev = Y["1"] - BH / 2
for s, name, c in enc:
    box(XE, Y[s], wid(c), BH, ENC, f"{name}\n{c}")
    arrow((XE, prev - 0.4), (XE, Y[s] + BH / 2 + 0.4)); prev = Y[s] - BH / 2
ax.text(XE, Y["32"] - BH / 2 - 2.2, "ResNet-34 인코더", ha="center", va="top", fontsize=5.2, fontweight="bold")

# 디코더 (각 블록: 2× upsample → skip concat → 3×3 conv ×2)
dec = [("16", 256), ("8", 128), ("4", 64), ("2", 32), ("1", 16)]
arrow((XE + wid(512) / 2 + 0.4, Y["32"]), (XD - wid(256) / 2 - 0.4, Y["16"] - 1.0), rad=0.25)
prev = None
for s, c in dec:
    box(XD, Y[s], wid(c), BH, DEC, f"{c}")
    if prev is not None:
        arrow((XD, prev + 0.4), (XD, Y[s] - BH / 2 - 0.4))
    prev = Y[s] + BH / 2
for s, _, c in enc[:-1]:   # skip 연결: 같은 해상도의 인코더 특징을 이어 붙임
    arrow((XE + wid(c) / 2 + 0.6, Y[s]), (XD - wid(dict(dec)[s]) / 2 - 0.6, Y[s]),
          ls=(0, (2, 1.5)), color="#777777", lw=0.5)
ax.text((XE + XD) / 2 + 1, Y["8"] + 1.3, "skip 연결", ha="center", va="bottom", fontsize=4.4, color="#666666")
ax.text(XD, Y["32"] - BH / 2 - 2.2, "U-Net 디코더\n(2배 업샘플, 연결, 3×3 conv ×2)", ha="center", va="top",
        fontsize=5.2, fontweight="bold", linespacing=1.1)

# 출력 헤드
XH = 64
box(XH, Y["1"] + 0.5, 14, 7.2, HEAD1, "S1 헤드\n3×3 conv\n출력 4채널", fs=4.8)
box(XH, Y["4"] + 4.5, 14, 7.2, HEAD2, "S2 헤드\n3×3 conv\n출력 1채널", fs=4.8)
arrow((XD + wid(16) / 2 + 0.5, Y["1"]), (XH - 7 - 0.6, Y["1"] + 0.5))
arrow((XD + wid(16) / 2 + 0.5, Y["1"] - 1.2), (XH - 7 - 0.6, Y["4"] + 5.5), rad=-0.2)
ax.text(XH + 8.6, Y["1"] + 3.4, "배경/팔/정맥\n(softmax)\nCE + Dice", ha="left", va="center", fontsize=4.5, linespacing=1.05)
ax.text(XH + 8.6, Y["1"] - 3.6, "팔오금\n(sigmoid)\nfocal", ha="left", va="center", fontsize=4.5, linespacing=1.05)
ax.text(XH + 8.6, Y["4"] + 4.5, "채혈 후보\n(sigmoid)\nfocal, σ=4", ha="left", va="center", fontsize=4.5, linespacing=1.05)

# 2단계 초기화와 추론 후처리
box(80, 32.5, 36, 11.5, NOTE, "", ls=(0, (2, 1)))
ax.text(80, 32.5, "S2: 별도 네트워크, 5-fold 교차검증\n인코더·디코더: S1 가중치로 초기화\n헤드만 새로 둠\n(bias -4.6)",
        ha="center", va="center", fontsize=4.5, linespacing=1.15)
box(80, 15.5, 36, 12.5, "white", "")
ax.text(80, 15.5, "추론\n$p^*$ = argmax $H_c$·D($M_v$)\nθ = $M_v$의 국소 PCA\n(반경 10 px)",
        ha="center", va="center", fontsize=4.6, linespacing=1.2)

fig.savefig(os.path.join(FIG, "fig_arch.png")); print("saved fig_arch.png")
