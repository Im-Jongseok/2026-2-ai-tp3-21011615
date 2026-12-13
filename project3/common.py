"""공통 유틸: CUBITAL 데이터 로딩, 증강, 모델, 손실, 지표."""
import os, json, math, random
import numpy as np
import cv2
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SQ = os.path.join(DATA, "cubital", "square_dataset")
OUT = os.path.join(ROOT, "project3", "outputs")
os.makedirs(OUT, exist_ok=True)

H, W = 288, 512          # 16:9 레터박스의 유효 영역 (512x512 중 112~399행)
ROW0 = 112
MEAN, STD = 0.45, 0.25


def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def person_split(seed=0):
    """참가자(person_id) 단위 분할 – 같은 사람의 양팔이 다른 분할에 섞이지 않게 함.
    간호사 검증 이미지(382장)는 데이터셋 이미지와 동일하므로, 그 참가자 전원을 테스트 세트로 고정하고
    나머지 참가자를 학습 90% / 검증 10%로 나눈다."""
    df = pd.read_csv(os.path.join(SQ, "dataset.csv"))
    nurse_idx = nurse_dataset_index()
    te = set(df.person_id[[i for i in nurse_idx if i >= 0]])
    pids = sorted(set(df.person_id.unique()) - te)
    rng = np.random.RandomState(seed); rng.shuffle(pids)
    a = int(.9 * len(pids))
    tr, va = set(pids[:a]), set(pids[a:])
    return (df[df.person_id.isin(tr)].reset_index(drop=True),
            df[df.person_id.isin(va)].reset_index(drop=True),
            df[df.person_id.isin(te)].reset_index(drop=True))


def nurse_dataset_index(thr=0.9):
    """간호사 이미지 i -> dataset.csv 행 번호 (구조 상관 < thr 이면 -1: 대응 이미지 없음).
    prepare_val.py / match 단계에서 저장한 outputs/val_match.npy 사용."""
    m = np.load(os.path.join(OUT, "val_match.npy"))
    return [int(b) if s >= thr else -1 for b, s in zip(m[:, 0], m[:, 1])]


def load_rows(df):
    imgs, masks, fossa = [], [], []
    for r in df.itertuples():
        im = cv2.imread(os.path.join(SQ, r.preprocessed_image), 0)[ROW0:ROW0 + H]
        m = cv2.imread(os.path.join(SQ, r.mask), 0)[ROW0:ROW0 + H]
        imgs.append(im); masks.append(m)
        fossa.append((r.acf_center_x, r.acf_center_y - ROW0))
    return np.stack(imgs), np.stack(masks), np.array(fossa, np.float32)


def gaussian_map(pts, sigma, h=H, w=W):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.zeros((h, w), np.float32)
    for x, y in pts:
        g = np.maximum(g, np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)))
    return g.astype(np.float32)


def random_affine(geo=True):
    if not geo:
        return np.float32([[1, 0, 0], [0, 1, 0]])
    ang = random.uniform(-180, 180) if random.random() < 0.5 else random.uniform(-20, 20)
    sc = random.uniform(0.55, 1.3)
    tx, ty = random.uniform(-0.15, 0.15) * W, random.uniform(-0.15, 0.15) * H
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
    M[:, 2] += (tx, ty)
    if random.random() < 0.5:   # 좌우 반전
        M = np.float32([[-1, 0, W - 1], [0, 1, 0]]) @ np.vstack([M, [0, 0, 1]])
    return M.astype(np.float32)


def photometric(im):
    im = im.astype(np.float32)
    a, b = random.uniform(0.7, 1.3), random.uniform(-25, 25)
    im = im * a + b
    if random.random() < 0.3:
        g = random.uniform(0.7, 1.4); im = 255 * (np.clip(im, 0, 255) / 255) ** g
    if random.random() < 0.3:
        im = cv2.GaussianBlur(im, (0, 0), random.uniform(0.3, 1.2))
    if random.random() < 0.3:
        im = im + np.random.randn(*im.shape).astype(np.float32) * random.uniform(2, 8)
    return np.clip(im, 0, 255)


class SegDS(torch.utils.data.Dataset):
    def __init__(self, imgs, masks, fossa, train, geo=True):
        self.i, self.m, self.f, self.train, self.geo = imgs, masks, fossa, train, geo

    def __len__(self):
        return len(self.i)

    def __getitem__(self, k):
        im, m, f = self.i[k], self.m[k], self.f[k].copy()
        if self.train:
            M = random_affine(self.geo)
            im = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
            m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
            f = M @ np.array([f[0], f[1], 1.0])
            im = photometric(im)
        hm = gaussian_map([f], 6.0) if (0 <= f[0] < W and 0 <= f[1] < H) else np.zeros((H, W), np.float32)
        x = (im.astype(np.float32) / 255 - MEAN) / STD
        return (torch.from_numpy(np.repeat(x[None], 3, 0)), torch.from_numpy(m.astype(np.int64)),
                torch.from_numpy(hm[None]))


def make_seg_model(encoder="resnet34", pretrained=True, arch="unet"):
    # 출력 4채널: 배경/팔/정맥 로짓 3 + 팔오금(fossa) 히트맵 로짓 1
    # arch="unetpp": 중첩·조밀 skip 연결(UNet++)로 가는 정맥의 세부를 보강하는 변형
    Net = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus}[arch]
    m = Net(encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=4)
    with torch.no_grad():   # 히트맵 출력 초기 확률 ≈ 0.01 (CenterNet 초기화)
        m.segmentation_head[0].bias[3] = -4.6
    return m


def focal_heatmap_loss(logit, gt, alpha=2, beta=4):
    """CenterNet 방식의 penalty-reduced focal loss."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = gt.ge(0.99).float()
    neg = 1 - pos
    pl = torch.log(p) * (1 - p) ** alpha * pos
    nl = torch.log(1 - p) * p ** alpha * (1 - gt) ** beta * neg
    npos = pos.sum().clamp(min=1)
    return -(pl.sum() + nl.sum()) / npos


def soft_dice_loss(logits, target, cls=2, eps=1.0):
    p = logits.softmax(1)[:, cls]
    t = (target == cls).float()
    inter = (p * t).sum((1, 2)); den = p.sum((1, 2)) + t.sum((1, 2))
    return (1 - (2 * inter + eps) / (den + eps)).mean()


def dice_iou(pred, gt):
    """이진 마스크 쌍의 Dice, IoU (둘 다 비어 있으면 1)."""
    inter = np.logical_and(pred, gt).sum(); s = pred.sum() + gt.sum()
    union = np.logical_or(pred, gt).sum()
    return (2 * inter / s if s else 1.0), (inter / union if union else 1.0)


def to_tensor_img(gray):
    x = (gray.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(np.repeat(x[None], 3, 0))


@torch.no_grad()
def predict_seg(model, grays, dev, bs=16, tta=True):
    """gray uint8 (N,H,W) -> vein prob (N,H,W), fossa heatmap (N,H,W), class argmax."""
    model.eval()
    vp, fh, am = [], [], []
    for s in range(0, len(grays), bs):
        x = torch.stack([to_tensor_img(g) for g in grays[s:s + bs]]).to(dev)
        o = model(x)
        if tta:
            o = (o + model(x.flip(-1)).flip(-1)) / 2
        pr = o[:, :3].softmax(1)
        vp.append(pr[:, 2].cpu().numpy()); am.append(pr.argmax(1).cpu().numpy().astype(np.uint8))
        fh.append(torch.sigmoid(o[:, 3]).cpu().numpy())
    return np.concatenate(vp), np.concatenate(fh), np.concatenate(am)


def argmax2d(hm):
    k = int(np.argmax(hm)); return np.array([k % hm.shape[1], k // hm.shape[1]], np.float32)
