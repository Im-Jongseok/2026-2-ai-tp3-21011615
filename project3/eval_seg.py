"""1단계 재평가: 학습된 분할 가중치(outputs/seg_<name>.pt)로 테스트 664장의 지표를 다시 계산한다.

train_seg.py 의 마지막 테스트 평가와 같은 코드(좌우 반전 TTA, 전역 Dice/IoU, 팔 Dice, 팔오금 오차)를 쓰며,
학습 때 저장된 값과 나란히 출력한다. --write 를 주면 seg_<name>.json 의 test_* 값을 재계산 값으로 바꾼다
(evaluate.py 의 [Table 1]이 이 값을 읽는다).

    python eval_seg.py                 # outputs/seg_*.pt 전부
    python eval_seg.py --names full unetpp --write
"""
import argparse, glob, json, os
import numpy as np, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--names", nargs="*", default=None, help="모델 이름 (기본: outputs/seg_*.pt 전부)")
ap.add_argument("--write", action="store_true", help="재계산 값을 seg_<name>.json 에 기록")
a = ap.parse_args()

dev = device()
_, _, te = person_split()
Xte, Mte, Fte = load_rows(te)
names = a.names or sorted(os.path.basename(p)[4:-3] for p in glob.glob(os.path.join(OUT, "seg_*.pt")))
print(f"device {dev}, test {len(te)} images, models {names}", flush=True)

KEYS = ["test_vein_dice_global", "test_vein_iou_global", "test_vein_dice_per_image",
        "test_arm_dice_global", "test_fossa_err_median_px"]
for name in names:
    js = os.path.join(OUT, f"seg_{name}.json")
    r = json.load(open(js))
    m = make_seg_model(r["args"].get("encoder", "resnet34"), False, r["args"].get("arch", "unet"))
    m.load_state_dict(torch.load(os.path.join(OUT, f"seg_{name}.pt"), map_location=dev)); m.to(dev)
    with torch.no_grad():
        vp, fh, am = predict_seg(m, Xte, dev, tta=True)
    pred, gt = am == 2, Mte == 2
    inter = np.logical_and(pred, gt).sum()
    ferr = [np.linalg.norm(argmax2d(h) - f) for h, f in zip(fh, Fte)]
    new = dict(test_vein_dice_global=float(2 * inter / (pred.sum() + gt.sum())),
               test_vein_iou_global=float(inter / np.logical_or(pred, gt).sum()),
               test_vein_dice_per_image=float(np.mean([dice_iou(p == 2, g == 2)[0] for p, g in zip(am, Mte)])),
               test_arm_dice_global=float(dice_iou(am == 1, Mte == 1)[0]),
               test_fossa_err_px=float(np.mean(ferr)), test_fossa_err_median_px=float(np.median(ferr)))
    print(f"[{name}]", "  ".join(f"{k[5:]} {r[k]:.4f}->{new[k]:.4f}" for k in KEYS), flush=True)
    if a.write:
        r.update(new); r["reevaluated_on"] = str(dev)
        json.dump(r, open(js, "w"), indent=1)
