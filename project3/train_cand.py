"""2단계: 채혈 후보 히트맵 학습 (간호사 382장, 참가자 단위 5-fold 교차검증).
입력 채널 구성(--inputs):
  img      : [영상, 영상, 영상]                      – 분할 정보 없이 영상만 사용
  img_seg  : [영상, 정맥 확률, 팔오금 히트맵]         – 1단계 출력을 입력 채널로 결합한 비교 설정
초기화(--init):
  imagenet : ImageNet 사전학습 인코더 (--encoder resnet18 기본 구성, resnet34 대조군)
  seg      : 1단계 분할 모델(--seg)의 인코더·디코더 가중치로 시작하고 출력 헤드만 새로 둠
최종 제안 설정은 --inputs img --init seg --seg full --tag img_seginit 이다.
각 fold의 out-of-fold 예측 히트맵을 outputs/cand_oof_<tag>.npz 에 저장한다."""
import argparse, json, os, time
import numpy as np, torch, cv2, random
from sklearn.model_selection import GroupKFold
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default="img_seg", choices=["img", "img_seg"])
ap.add_argument("--seg", default="full")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--sigma", type=float, default=4.0)
ap.add_argument("--encoder", default="resnet18")
ap.add_argument("--init", default="imagenet", choices=["imagenet", "seg"],
                help="seg: 1단계 정맥 분할 모델(--seg)의 인코더·디코더 가중치로 시작 (분할 표현 전이)")
ap.add_argument("--tag", default=None, help="출력 파일 이름 (기본: --inputs 값)")
a = ap.parse_args()
TAG = a.tag or a.inputs
seed_all(0); dev = device()

df = pd.read_csv(os.path.join(SQ, "dataset.csv"))
P = json.load(open(os.path.join(OUT, "val_points.json")))
idx = nurse_dataset_index()
keep = [i for i, k in enumerate(idx) if k >= 0]
rows = df.iloc[[idx[i] for i in keep]].reset_index(drop=True)
X, Mgt, _ = load_rows(rows)
pts = [[p for n in ("aleyda", "danithsa", "paula") for p in P["points"][i][n]] for i in keep]
groups = rows.person_id.values

# 1단계 모델 출력 (이 참가자들은 1단계 학습에 쓰이지 않음)
cache = os.path.join(OUT, f"stage1_{a.seg}_nurse.npz")
if not os.path.exists(cache):
    s1args = json.load(open(os.path.join(OUT, f"seg_{a.seg}.json")))["args"]   # unetpp 등 1단계 구조를 그대로 만든다
    seg = make_seg_model(s1args.get("encoder", "resnet34"), False, s1args.get("arch", "unet"))
    seg.load_state_dict(torch.load(os.path.join(OUT, f"seg_{a.seg}.pt"), map_location=dev)); seg.to(dev)
    vp, fh, am = predict_seg(seg, X, dev)
    tmp = cache + f".{os.getpid()}.npz"          # 동시 실행 대비 원자적 저장
    np.savez_compressed(tmp, vp=vp, fh=fh, am=am); os.replace(tmp, cache)
s1 = np.load(cache); VP, FH = s1["vp"], s1["fh"]


def stack_inp(k):
    im = X[k].astype(np.float32)
    if a.inputs == "img":
        return np.stack([im, im, im], -1)
    return np.stack([im, VP[k] * 255, FH[k] * 255], -1)


class CandDS(torch.utils.data.Dataset):
    def __init__(self, ids, train): self.ids, self.train = ids, train
    def __len__(self): return len(self.ids)
    def __getitem__(self, j):
        k = self.ids[j]; inp = stack_inp(k); p = np.array(pts[k], np.float32)
        if self.train:
            ang = random.uniform(-25, 25); sc = random.uniform(0.85, 1.15)
            M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
            M[:, 2] += (random.uniform(-0.08, 0.08) * W, random.uniform(-0.08, 0.08) * H)
            if random.random() < 0.5:
                M = (np.float32([[-1, 0, W - 1], [0, 1, 0]]) @ np.vstack([M, [0, 0, 1]]))
            inp = cv2.warpAffine(inp, M.astype(np.float32), (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
            inp[..., 0] = photometric(inp[..., 0])
            p = (M @ np.c_[p, np.ones(len(p))].T).T
        hm = gaussian_map(p, a.sigma)
        x = (inp / 255 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32)), torch.from_numpy(hm[None])


oof = np.zeros((len(keep), H, W), np.float16); log = []
t0 = time.time()
for fold, (tri, tei) in enumerate(GroupKFold(5).split(np.arange(len(keep)), groups=groups)):
    seed_all(fold)
    if a.init == "seg":
        # 1단계와 같은 구조로 만들고 분할 헤드를 뺀 encoder·decoder 가중치를 옮긴다 (1단계는 테스트 참가자를 학습하지 않음)
        s1cfg = json.load(open(os.path.join(OUT, f"seg_{a.seg}.json")))["args"]
        model = make_seg_model(s1cfg.get("encoder", "resnet34"), False, s1cfg.get("arch", "unet"))
        a.encoder = s1cfg.get("encoder", "resnet34")   # 기록(cand_<tag>.json)에 실제 인코더를 남긴다
        model.load_state_dict(torch.load(os.path.join(OUT, f"seg_{a.seg}.pt"), map_location="cpu"))
        old_head = model.segmentation_head[0]
        model.segmentation_head[0] = torch.nn.Conv2d(old_head.in_channels, 1, old_head.kernel_size, padding=old_head.padding)
    else:
        model = smp.Unet(a.encoder, encoder_weights="imagenet", in_channels=3, classes=1)
    with torch.no_grad():
        model.segmentation_head[0].bias.fill_(-4.6)
    model = model.to(dev)
    dl = torch.utils.data.DataLoader(CandDS(tri, True), batch_size=a.bs, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    for ep in range(a.epochs):
        model.train(); tl = 0
        for x, hm in dl:
            x, hm = x.to(dev), hm.to(dev)
            loss = focal_heatmap_loss(model(x), hm)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
    model.eval()
    with torch.no_grad():
        for s in range(0, len(tei), 16):
            ids = tei[s:s + 16]
            x = torch.stack([CandDS([k], False)[0][0] for k in ids]).to(dev)
            o = (torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(-1))).flip(-1)) / 2
            oof[ids] = o[:, 0].cpu().numpy().astype(np.float16)
    log.append(dict(fold=fold, n_train=len(tri), n_test=len(tei), final_loss=tl / len(dl)))
    print(f"fold {fold}: train {len(tri)} test {len(tei)} loss {tl/len(dl):.3f} ({time.time()-t0:.0f}s)", flush=True)

np.savez_compressed(os.path.join(OUT, f"cand_oof_{TAG}.npz"), hm=oof, keep=np.array(keep))
json.dump(dict(args=vars(a), log=log, time_s=time.time() - t0), open(os.path.join(OUT, f"cand_{TAG}.json"), "w"), indent=1)
