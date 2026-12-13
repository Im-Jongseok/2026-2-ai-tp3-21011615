"""1단계: 정맥 분할 + 팔오금 히트맵 멀티태스크 U-Net 학습 (CUBITAL, 참가자 단위 분할)."""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="full")
ap.add_argument("--encoder", default="resnet34")
ap.add_argument("--arch", default="unet", choices=["unet", "unetpp"])
ap.add_argument("--no_pretrain", action="store_true")
ap.add_argument("--no_dice", action="store_true")
ap.add_argument("--no_geo", action="store_true", help="회전·스케일 증강 제거")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--max_iters", type=int, default=0, help="속도 측정용")
a = ap.parse_args()

seed_all(0)
dev = device()
tr, va, te = person_split()
Xtr, Mtr, Ftr = load_rows(tr); Xva, Mva, Fva = load_rows(va); Xte, Mte, Fte = load_rows(te)
print(f"train {len(tr)} / val {len(va)} / test {len(te)} images", flush=True)

dl = torch.utils.data.DataLoader(SegDS(Xtr, Mtr, Ftr, True, geo=not a.no_geo), batch_size=a.bs,
                                 shuffle=True, num_workers=0, drop_last=True)
model = make_seg_model(a.encoder, not a.no_pretrain, a.arch).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
steps = a.epochs * len(dl)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
cw = torch.tensor([1.0, 1.0, 3.0], device=dev)


def evaluate(X, M, Fc):
    vp, fh, am = predict_seg(model, X, dev, tta=False)
    pred, gt = am == 2, M == 2
    inter = np.logical_and(pred, gt).sum(); dice = 2 * inter / (pred.sum() + gt.sum())
    ferr = np.mean([np.linalg.norm(argmax2d(h) - f) for h, f in zip(fh, Fc)])
    return float(dice), float(ferr)


best, log = -1, []
t0 = time.time(); it = 0
for ep in range(a.epochs):
    model.train(); tl = 0
    for x, m, hm in dl:
        x, m, hm = x.to(dev), m.to(dev), hm.to(dev)
        o = model(x)
        loss = F.cross_entropy(o[:, :3], m, weight=cw)
        if not a.no_dice:
            loss = loss + soft_dice_loss(o[:, :3], m)
        loss = loss + 0.1 * focal_heatmap_loss(o[:, 3:4], hm)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tl += loss.item(); it += 1
        if a.max_iters and it >= a.max_iters:
            print(f"{it} iters in {time.time()-t0:.1f}s  ({(time.time()-t0)/it:.3f}s/it, {len(dl)} it/epoch)")
            raise SystemExit
    d, fe = evaluate(Xva, Mva, Fva)
    log.append(dict(epoch=ep, loss=tl / len(dl), val_dice=d, val_fossa_err=fe))
    print(f"ep {ep:02d} loss {tl/len(dl):.4f} val vein Dice {d:.4f} fossa err {fe:.1f}px  ({time.time()-t0:.0f}s)", flush=True)
    if d > best:
        best = d; torch.save(model.state_dict(), os.path.join(OUT, f"seg_{a.name}.pt"))

model.load_state_dict(torch.load(os.path.join(OUT, f"seg_{a.name}.pt"), map_location=dev))
vp, fh, am = predict_seg(model, Xte, dev, tta=True)
ds = [dice_iou(p == 2, g == 2) for p, g in zip(am, Mte)]
pred, gt = am == 2, Mte == 2
inter = np.logical_and(pred, gt).sum()
res = dict(name=a.name, args=vars(a), best_val_dice=best,
           test_vein_dice_global=float(2 * inter / (pred.sum() + gt.sum())),
           test_vein_iou_global=float(inter / np.logical_or(pred, gt).sum()),
           test_vein_dice_per_image=float(np.mean([d for d, _ in ds])),
           test_arm_dice_global=float(dice_iou(am == 1, Mte == 1)[0]),
           test_fossa_err_px=float(np.mean([np.linalg.norm(argmax2d(h) - f) for h, f in zip(fh, Fte)])),
           test_fossa_err_median_px=float(np.median([np.linalg.norm(argmax2d(h) - f) for h, f in zip(fh, Fte)])),
           log=log, train_time_s=time.time() - t0)
json.dump(res, open(os.path.join(OUT, f"seg_{a.name}.json"), "w"), indent=1)
print({k: v for k, v in res.items() if k != "log"})
