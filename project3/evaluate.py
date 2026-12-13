"""평가: (1) 정맥 분할 Ablation, (2) 채혈 후보 위치 (간호사 382장, leave-one-nurse-out),
(3) 후보 방향(혈관 국소 축) 정렬 오차, (4) 그림 생성."""
import json, os, glob
import numpy as np, cv2, torch
from common import *

dev = device()
NURSES = ("aleyda", "danithsa", "paula")
S = 1920 / W            # 512 좌표 → 원본 1920x1080 좌표 배율 (3.75)
R = {}

df = pd.read_csv(os.path.join(SQ, "dataset.csv"))
P = json.load(open(os.path.join(OUT, "val_points.json")))
idx = nurse_dataset_index()
keep = [i for i, k in enumerate(idx) if k >= 0]
rows = df.iloc[[idx[i] for i in keep]].reset_index(drop=True)
X, Mgt, Fgt = load_rows(rows)
NP = [{n: np.array(P["points"][i][n], np.float32).reshape(-1, 2) for n in NURSES} for i in keep]
POLY = [P["polygons"][i] for i in keep]

# ---------------------------------------------------------------- (1) 분할 Ablation
seg_rows = []
for js in sorted(glob.glob(os.path.join(OUT, "seg_*.json"))):
    r = json.load(open(js)); name = r["name"]
    cache = os.path.join(OUT, f"stage1_{name}_nurse.npz")
    if not os.path.exists(cache):
        m = make_seg_model(r["args"].get("encoder", "resnet34"), False, r["args"].get("arch", "unet")); m.load_state_dict(torch.load(os.path.join(OUT, f"seg_{name}.pt"), map_location=dev)); m.to(dev)
        vp, fh, am = predict_seg(m, X, dev); np.savez_compressed(cache, vp=vp, fh=fh, am=am)
    am = np.load(cache)["am"]
    # CUBITAL 저자 지표: 간호사가 칠한 픽셀 중 예측 정맥에 포함되는 비율 (이미지별 → 간호사별 → 평균)
    per_n = []
    for n in NURSES:
        fr = []
        for k in range(len(keep)):
            pm = np.zeros((H, W), np.uint8)
            for poly in POLY[k][n]:
                cv2.fillPoly(pm, [np.round(np.array(poly)).astype(np.int32)], 1)
            if pm.sum():
                fr.append((pm & (am[k] == 2)).sum() / pm.sum())
        per_n.append(np.mean(fr))
    seg_rows.append(dict(name=name, dice=r["test_vein_dice_global"], iou=r["test_vein_iou_global"],
                         dice_img=r["test_vein_dice_per_image"], arm_dice=r["test_arm_dice_global"],
                         fossa_err_px1080=r["test_fossa_err_median_px"] * S, nurse_agree=float(np.mean(per_n)),
                         epochs=r["args"]["epochs"], area_ratio=float((am == 2).sum() / (Mgt == 2).sum())))
R["segmentation"] = seg_rows
# 정답 마스크로 계산한 같은 지표 (상한 참고값)
per_n = []
for n in NURSES:
    fr = []
    for k in range(len(keep)):
        pm = np.zeros((H, W), np.uint8)
        for poly in POLY[k][n]:
            cv2.fillPoly(pm, [np.round(np.array(poly)).astype(np.int32)], 1)
        if pm.sum():
            fr.append((pm & (Mgt[k] == 2)).sum() / pm.sum())
    per_n.append(np.mean(fr))
R["nurse_agree_with_gt_mask"] = float(np.mean(per_n))

# ---------------------------------------------------------------- (2) 후보 위치
STAGE1 = os.environ.get("STAGE1", "full")   # 게이팅·방향·규칙에 쓰는 1단계 모델
s1 = np.load(os.path.join(OUT, f"stage1_{STAGE1}_nurse.npz")); VP, FH, AM = s1["vp"], s1["fh"], s1["am"]


def rule_candidate(k, sigma=30.0):
    """규칙 기반: 예측 정맥 내부 두께(거리변환) × 예측 팔오금 근접도가 최대인 점."""
    vein = (AM[k] == 2).astype(np.uint8); f = argmax2d(FH[k])
    if vein.sum() == 0:
        return f
    dt = cv2.distanceTransform(vein, cv2.DIST_L2, 3)
    yy, xx = np.mgrid[0:H, 0:W]
    score = dt * np.exp(-((xx - f[0]) ** 2 + (yy - f[1]) ** 2) / (2 * sigma ** 2))
    return argmax2d(score)


def gated(hm, k, r=3):
    vein = cv2.dilate((AM[k] == 2).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    return argmax2d(hm * vein) if vein.sum() and (hm * vein).max() > 0 else argmax2d(hm)


methods = {"Fossa point": [argmax2d(FH[k]) for k in range(len(keep))],
           "Rule (thickness x fossa)": [rule_candidate(k) for k in range(len(keep))]}
for inp, label in (("img", "Heatmap (image only)"), ("img_seg", "Heatmap (image+seg)"),
                   ("img_r34", "Heatmap (image, R34 ImageNet init)"), ("img_seginit", "Heatmap (image, R34 seg init)")):
    f = os.path.join(OUT, f"cand_oof_{inp}.npz")
    if os.path.exists(f):
        hm = np.load(f)["hm"].astype(np.float32)
        methods[label] = [argmax2d(hm[k]) for k in range(len(keep))]
        methods[label + " + vein gating"] = [gated(hm[k], k) for k in range(len(keep))]
PROP_TAG = os.environ.get("PROP_TAG", "img_seginit")   # 최종 제안 설정의 후보 모델
PROP_KEY = {"img": "Heatmap (image only)", "img_seginit": "Heatmap (image, R34 seg init)", "img_r34": "Heatmap (image, R34 ImageNet init)"}[PROP_TAG] + " + vein gating"
HM_PROP = np.load(os.path.join(OUT, f"cand_oof_{PROP_TAG}.npz"))["hm"].astype(np.float32) if os.path.exists(os.path.join(OUT, f"cand_oof_{PROP_TAG}.npz")) else None
R["proposed"] = PROP_KEY

DT_GT = [cv2.distanceTransform(1 - (m == 2).astype(np.uint8), cv2.DIST_L2, 3) for m in Mgt]


def on_vein(k, p, tol=2.0):
    x, y = int(np.clip(round(p[0]), 0, W - 1)), int(np.clip(round(p[1]), 0, H - 1))
    return float(DT_GT[k][y, x] <= tol)


def loo_dist(pred_fn):
    """leave-one-nurse-out: 간호사 한 명을 빼고 나머지 두 명의 표시 중 가장 가까운 점까지 거리(원본 px)."""
    out = []
    for k in range(len(keep)):
        for held in NURSES:
            ref = np.concatenate([NP[k][n] for n in NURSES if n != held])
            q = pred_fn(k, held)
            if len(ref) == 0 or q is None or len(q) == 0:
                continue
            for p in q:
                out.append(np.min(np.linalg.norm(ref - p, axis=1)) * S)
    return np.array(out)


def summarize(d, onv):
    return dict(mean=float(d.mean()), median=float(np.median(d)), hit30=float((d <= 30).mean()),
                hit60=float((d <= 60).mean()), on_vein=float(np.mean(onv)), n=int(len(d)))


loc = {}
human_d = loo_dist(lambda k, held: NP[k][held])
human_on = [on_vein(k, p) for k in range(len(keep)) for n in NURSES for p in NP[k][n]]
loc["Nurse (held-out) vs other nurses"] = summarize(human_d, human_on)
for name, cands in methods.items():
    d = loo_dist(lambda k, held, c=cands: [c[k]])
    loc[name] = summarize(d, [on_vein(k, cands[k]) for k in range(len(keep))])
R["localization"] = loc


def per_image(cands):
    return [np.array([np.min(np.linalg.norm(np.concatenate([NP[k][n] for n in NURSES if n != h]) - cands[k], axis=1)) * S
                      for h in NURSES if len(np.concatenate([NP[k][n] for n in NURSES if n != h]))]) for k in range(len(keep))]


def paired_boot(a_key, b_key, B=2000, seed=0):
    """이미지 단위 쌍체 부트스트랩: (a - b)의 Hit@30(%p)·평균 거리(px) 차이 95% 구간."""
    A, Bm = per_image(methods[a_key]), per_image(methods[b_key]); rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        idx = rng.integers(0, len(A), len(A))
        a = np.concatenate([A[i] for i in idx]); b = np.concatenate([Bm[i] for i in idx])
        out.append(((a <= 30).mean() - (b <= 30).mean(), a.mean() - b.mean()))
    out = np.array(out)
    return dict(a=a_key, b=b_key, d_hit30_ci=[float(x) for x in np.percentile(out[:, 0], [2.5, 97.5])],
                d_mean_ci=[float(x) for x in np.percentile(out[:, 1], [2.5, 97.5])])


BASE_KEY = "Heatmap (image only) + vein gating"
if PROP_KEY in methods and PROP_KEY != BASE_KEY:
    R["bootstrap_prop_vs_base"] = paired_boot(PROP_KEY, BASE_KEY)

# ---------------------------------------------------------------- (3) 방향 (혈관 국소 축)


def local_axis(mask, p, r=10, snap=4):
    """p 근처 정맥 픽셀로 스냅한 뒤, 반경 r 내 같은 연결요소 픽셀의 주성분 방향(도, 0~180)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    d = np.hypot(xs - p[0], ys - p[1]); j = np.argmin(d)
    if d[j] > snap:
        return None
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    c = lab[ys[j], xs[j]]; sel = (lab[ys, xs] == c) & (np.hypot(xs - xs[j], ys - ys[j]) <= r)
    if sel.sum() < 5:
        return None
    pts = np.c_[xs[sel], ys[sel]].astype(np.float32); pts -= pts.mean(0)
    w, v = np.linalg.eigh(pts.T @ pts); ax = v[:, -1]
    return float(np.degrees(np.arctan2(ax[1], ax[0])) % 180)


def arm_axis(k):
    ys, xs = np.nonzero(AM[k] >= 1)   # 팔(1)+정맥(2)
    pts = np.c_[xs, ys].astype(np.float32); pts -= pts.mean(0)
    w, v = np.linalg.eigh(pts.T @ pts); ax = v[:, -1]
    return float(np.degrees(np.arctan2(ax[1], ax[0])) % 180)


def adiff(a, b):
    d = abs(a - b) % 180; return min(d, 180 - d)


def dir_eval(points_fn):
    e_v, e_arm, miss = [], [], 0
    for k in range(len(keep)):
        for p in points_fn(k):
            g = local_axis(Mgt[k] == 2, p)
            if g is None:
                continue
            q = local_axis(AM[k] == 2, p, snap=6)
            e_arm.append(adiff(arm_axis(k), g))
            if q is None:
                miss += 1; continue
            e_v.append(adiff(q, g))
    e_v, e_arm = np.array(e_v), np.array(e_arm)
    return dict(vein_axis=dict(mean=float(e_v.mean()), median=float(np.median(e_v)), lt15=float((e_v < 15).mean()),
                               lt30=float((e_v < 30).mean()), n=int(len(e_v)), no_pred_vein=int(miss)),
                arm_axis=dict(mean=float(e_arm.mean()), median=float(np.median(e_arm)), lt15=float((e_arm < 15).mean()),
                              lt30=float((e_arm < 30).mean()), n=int(len(e_arm))))


R["direction_at_nurse_points"] = dir_eval(lambda k: [p for n in NURSES for p in NP[k][n]])
if PROP_KEY in methods:
    c = methods[PROP_KEY]
    R["direction_at_proposed_candidates"] = dir_eval(lambda k: [c[k]])
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print(json.dumps(R, indent=1))

# ---------------------------------------------------------------- (4) 그림
FIG = os.path.join(ROOT, "project3", "figures"); os.makedirs(FIG, exist_ok=True)
if HM_PROP is not None:
    cand = methods[PROP_KEY]
    d_each = np.array([min(np.linalg.norm(np.concatenate([NP[k][n] for n in NURSES]) - cand[k], axis=1)) for k in range(len(keep))])
    order = np.argsort(d_each)
    picks = [order[int(len(order) * q)] for q in (0.15, 0.45, 0.8)]   # 쉬운/중간/어려운 예
    tiles = []
    for k in picks:
        c = cand[k].astype(int); half = 70
        x0 = int(np.clip(c[0] - half, 0, W - 2 * half)); y0 = int(np.clip(c[1] - half, 0, H - 2 * half))
        crop = lambda im: cv2.resize(im[y0:y0 + 2 * half, x0:x0 + 2 * half], (280, 280), interpolation=cv2.INTER_NEAREST)
        g = cv2.cvtColor(X[k], cv2.COLOR_GRAY2BGR)
        a1 = g.copy()
        a2 = g.copy(); a2[Mgt[k] == 2] = (0.4 * a2[Mgt[k] == 2] + [0, 0, 150]).astype(np.uint8)
        for n, col in zip(NURSES, [(0, 255, 255), (255, 128, 0), (0, 220, 0)]):
            for p in NP[k][n]:
                cv2.circle(a2, tuple(np.round(p).astype(int)), 2, col, -1)
        a3 = g.copy(); a3[AM[k] == 2] = (0.4 * a3[AM[k] == 2] + [0, 150, 0]).astype(np.uint8)
        hmc = cv2.applyColorMap((np.clip(HM_PROP[k] / max(HM_PROP[k].max(), 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        a4 = cv2.addWeighted(g, 0.55, hmc, 0.45, 0)
        ang = local_axis(AM[k] == 2, cand[k], snap=6)
        cv2.circle(a4, tuple(c), 3, (255, 255, 255), -1)
        if ang is not None:
            dx, dy = 12 * np.cos(np.radians(ang)), 12 * np.sin(np.radians(ang))
            cv2.line(a4, (int(c[0] - dx), int(c[1] - dy)), (int(c[0] + dx), int(c[1] + dy)), (255, 255, 255), 1, cv2.LINE_AA)
        row = [crop(t) for t in (a1, a2, a3, a4)]
        tiles.append(np.concatenate([np.pad(t, ((3, 3), (3, 3), (0, 0)), constant_values=255) for t in row], 1))
    cv2.imwrite(os.path.join(FIG, "fig_qualitative.png"), np.concatenate(tiles, 0))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from kfont import use_korean_font
    plt.rcParams.update({"font.size": 8}); use_korean_font()
    fig, ax = plt.subplots(figsize=(2.9, 2.1), dpi=300)
    curves = [("간호사 간", lambda k, h: NP[k][h], "k", "--"),
              ("팔오금 점", lambda k, h: [methods["Fossa point"][k]], "#999999", ":"),
              ("규칙 기반", lambda k, h: [methods["Rule (thickness x fossa)"][k]], "#e69f00", "-"),
              ("히트맵 R18 + 정맥 제한", lambda k, h: [methods["Heatmap (image only) + vein gating"][k]], "#56b4e9", "-"),
              ("제안 (R34 분할 초기화 + 정맥 제한)", lambda k, h: [cand[k]], "#d55e00", "-")]
    rr = np.linspace(0, 200, 201)
    for lab, fn, col, ls in curves:
        d = loo_dist(fn)
        if len(d):
            ax.plot(rr, [(d <= r).mean() for r in rr], color=col, ls=ls, lw=1.3, label=lab)
    ax.set_xlabel("가장 가까운 간호사 표시까지의 거리 (px)"); ax.set_ylabel("누적 비율")
    ax.grid(alpha=.3); ax.legend(fontsize=6.2, loc="lower right", handlelength=1.6); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cdf.png")); print("figures saved")
