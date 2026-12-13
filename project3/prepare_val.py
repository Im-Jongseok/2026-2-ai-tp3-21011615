"""간호사 검증 세트(384장) 준비.
공개된 것은 간호사별로 채혈 지점을 색 점으로 찍은 PNG뿐이므로,
세 간호사 이미지에서 색 픽셀을 제외한 중앙값으로 원본 회색조 영상을 복원하고
(세 장 모두 가려진 픽셀은 인페인팅), 학습 데이터와 같은 16:9 → 512x288 형식으로 변환한다."""
import os, json, zipfile, warnings
import numpy as np, cv2
from common import DATA, OUT, H, W, SQ

VD = os.path.join(DATA, "validation")
NURSES = ["aleyda", "danithsa", "paula"]
for n in NURSES:
    if not os.path.isdir(os.path.join(VD, f"validation_{n}")) or len(os.listdir(os.path.join(VD, f"validation_{n}"))) < 384:
        zipfile.ZipFile(os.path.join(VD, f"validation_{n}.zip")).extractall(VD)

ann = json.load(open(os.path.join(VD, "validation_annotations.json")))["images"]
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
sx, sy = W / 1920, H / 1080

grays, pts, polys_small, stats = [], [], [], []
for rec in ann:
    fn = rec["filename"]
    stack, valid = [], []
    for n in NURSES:
        im = cv2.imread(os.path.join(VD, f"validation_{n}", fn)).astype(np.int16)
        b, g, r = im[..., 0], im[..., 1], im[..., 2]
        col = (np.abs(r - g) > 12) | (np.abs(b - g) > 12)
        col = cv2.dilate(col.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        stack.append(g.astype(np.float32)); valid.append(~col)
    stack, valid = np.stack(stack), np.stack(valid)
    arr = np.where(valid, stack, np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # 세 사본 모두 점인 화소(All-NaN) 경고
        med = np.nanmedian(arr, 0)
    hole = np.isnan(med)
    med = np.nan_to_num(med).astype(np.uint8)
    if hole.any():
        med = cv2.inpaint(med, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    # 세 간호사 이미지의 비-점 영역이 같은 원본인지 확인
    diffs = [np.abs(stack[i] - stack[j])[valid[i] & valid[j]].max() for i, j in ((0, 1), (0, 2), (1, 2))]
    stats.append(dict(file=fn, max_abs_diff=float(max(diffs)), holes=int(hole.sum())))
    full = clahe.apply(med)
    grays.append(cv2.resize(full, (W, H), interpolation=cv2.INTER_AREA))
    p = {}
    for n in NURSES:
        p[n] = [[s["centroid"]["x"] * sx, s["centroid"]["y"] * sy] for s in rec["annotations"].get(n, [])]
    pts.append(p)
    polys_small.append({n: [[[x * sx, y * sy] for x, y in s["polygon"]] for s in rec["annotations"].get(n, [])] for n in NURSES})

grays = np.stack(grays)
np.save(os.path.join(OUT, "val_gray.npy"), grays)
json.dump(dict(files=[r["filename"] for r in ann], points=pts, polygons=polys_small),
          open(os.path.join(OUT, "val_points.json"), "w"))
d = [s["max_abs_diff"] for s in stats]
print("images", len(grays), "max pixel diff between nurse copies (non-dot):", max(d), "inpainted px total:", sum(s["holes"] for s in stats))

# 학습 데이터(2016장)와의 대응 관계: 엣지(Laplacian) 기반 정규화 상관으로 같은 원본을 찾는다.
import pandas as pd
df = pd.read_csv(os.path.join(SQ, "dataset.csv"))
def feat(g, s=(128, 72)):
    v = cv2.resize(g, s, interpolation=cv2.INTER_AREA).astype(np.float32)
    v = cv2.Laplacian(cv2.GaussianBlur(v, (0, 0), 1), cv2.CV_32F).ravel()
    v -= v.mean(); return v / (np.linalg.norm(v) + 1e-6)
D = np.stack([feat(cv2.imread(os.path.join(SQ, p), 0)[112:400]) for p in df.preprocessed_image])
S = np.stack([feat(g) for g in grays]) @ D.T
best, top = S.argmax(1), np.sort(S, 1)[:, ::-1]
np.save(os.path.join(OUT, "val_match.npy"), np.stack([best, top[:, 0], top[:, 1]], 1))
ok = top[:, 0] >= 0.9
print("matched %d/%d (best NCC median %.3f, 2nd-best median %.3f)" % (ok.sum(), len(ok), np.median(top[:, 0]), np.median(top[:, 1])))
json.dump(dict(nurse_copy_max_diff=max(d), matched=int(ok.sum()), unmatched=[int(i) for i in np.where(~ok)[0]],
               ncc_best_median=float(np.median(top[:, 0])), ncc_second_median=float(np.median(top[:, 1]))),
          open(os.path.join(OUT, "val_prep_stats.json"), "w"), indent=1)
