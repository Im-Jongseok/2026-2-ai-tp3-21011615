"""논문 docx 생성 (KROC 양식 샘플의 서식 사용). 수치는 outputs/*.json 에서 읽는다.
영문 제목·영문 저자명·소속·Keywords·참고문헌 외의 본문, 캡션, 표는 한글로 쓴다."""
import json, os
from paper_docx import Paper

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = os.path.dirname(HERE)  # project3/
OUT = os.path.join(HERE, "outputs"); FIG = os.path.join(HERE, "figures")
TEMPLATE = os.path.join(ROOT, "docs", "[이승현] 맥락적 상호작용을 고려한 Affordance Grounding.docx")
DST = os.path.join(ROOT, "output", "paper", "[2026-2][AI]_텀프로젝트3_21011615_이종석.docx")

R = json.load(open(os.path.join(OUT, "results.json")))
VP = json.load(open(os.path.join(OUT, "val_prep_stats.json")))
SEG = {r["name"]: r for r in R["segmentation"]}
L = R["localization"]; D = R["direction_at_nurse_points"]; DC = R.get("direction_at_proposed_candidates")
pct = lambda x: f"{100 * x:.1f}"
f1 = lambda x: f"{x:.1f}"
f3 = lambda x: f"{x:.3f}"
NB = " "   # 숫자와 단위 사이 줄바꿈 방지

HUMAN = "Nurse (held-out) vs other nurses"; FOSSA = "Fossa point"; RULE = "Rule (thickness x fossa)"
# 기본 구성: 영상만 입력받는 ResNet-18 후보 히트맵 + 정맥 제한(vein gating).
# 최종 제안 설정(2.5절): 1단계 가중치로 초기화한 ResNet-34 후보 히트맵 + 정맥 제한 (evaluate.py가 기록).
PROP0 = "Heatmap (image only)"; SEGIN = "Heatmap (image+seg)"; SEGING = SEGIN + " + vein gating"
R34I = "Heatmap (image, R34 ImageNet init)"; R34S = "Heatmap (image, R34 seg init)"
BASE = PROP0 + " + vein gating"
PROP = R.get("proposed", BASE)
P_, H_, F_, RU_, SG_, B_ = L[PROP], L[HUMAN], L[FOSSA], L[RULE], L[SEGING], L[BASE]
RI_ = L[R34I + " + vein gating"]
BS = R.get("bootstrap_prop_vs_base")                        # 이미지 단위 쌍체 부트스트랩 95% 구간
full = SEG["full"]; upp = SEG.get("unetpp")
# 1단계를 UNet++로 바꿔 정맥 제한·방향에 쓴 평가 (STAGE1=unetpp PROP_TAG=img_seginit 실행 결과 사본)
_f = os.path.join(OUT, "results_unetpp_seginit.json")
RU = json.load(open(_f)) if os.path.exists(_f) else None
dv, da = D["vein_axis"], D["arm_axis"]


def abl_text():
    t = [f"[Table 1]에서 제안 설정의 정맥 Dice는 {f3(full['dice'])}, 간호사 일치율은 {pct(full['nurse_agree'])}%였다. 정답 마스크로 "
         f"계산한 일치율도 {pct(R['nurse_agree_with_gt_mask'])}%여서 간호사 표시의 일부는 정답 정맥 밖에 있다."]
    if "no_dice" in SEG:
        r = SEG["no_dice"]
        t.append(f"Dice 손실을 빼면 Dice가 {f3(r['dice'])}로 가장 크게 떨어지고 예측 면적이 정답의 {r['area_ratio']:.2f}배로 "
                 f"늘었다(제안 {full['area_ratio']:.2f}배).")
    if "no_pretrain" in SEG:
        t.append(f"사전학습을 빼면 {f3(SEG['no_pretrain']['dice'])}로 낮아졌다.")
    if "no_geo" in SEG:
        r = SEG["no_geo"]
        t.append(f"기하 증강을 빼면 정맥 Dice는 {f3(r['dice'])}로 소폭, 팔 Dice는 {f3(full['arm_dice'])}에서 {f3(r['arm_dice'])}로 "
                 "크게 떨어졌다.")
    t.append("간호사 일치율은 정맥을 넓게 예측할수록 커지므로 Dice와 함께 보아야 한다.")
    if upp:
        t.append(f"UNet++ 디코더는 정맥 Dice를 {f3(upp['dice'])}, IoU를 {f3(upp['iou'])}로 소폭 높이고 면적 비도 "
                 f"{upp['area_ratio']:.2f}로 정답에 가깝게 하였다.")
        if RU:
            u, ud = RU["localization"][PROP], RU["direction_at_proposed_candidates"]["vein_axis"]
            t.append(f"그러나 UNet++ 마스크로 정맥 제한과 방향을 계산하면 Hit@30이 {pct(u['hit30'])}%, 평균 거리가 "
                     f"{f1(u['mean'])}{NB}px로 U-Net 마스크({pct(P_['hit30'])}%, {f1(P_['mean'])}{NB}px)보다 나빠지고 후보 지점의 축 "
                     f"오차 중앙값만 {f1(DC['vein_axis']['median'])}°에서 {f1(ud['median'])}°로 줄었다. 분할의 향상이 후보 선택으로 "
                     "이어지지 않아 최종 1단계는 U-Net으로 유지하였다.")
    return " ".join(t)


def loc_text():
    P0 = L[PROP0]
    return (f"[Table 2]에서 팔오금 점은 중앙 거리 {F_['median']:.0f}{NB}px로 가장 멀고 {pct(F_['on_vein'])}%만 정맥 위에 놓였으며, "
            f"규칙 기반 방법은 {RU_['median']:.0f}{NB}px로 간호사 간 기준({H_['median']:.0f}{NB}px)과 비슷하였다. 영상만 입력받는 R18 "
            f"히트맵은 중앙 거리를 {P0['median']:.0f}{NB}px로 줄이고 Hit@30을 {pct(RU_['hit30'])}%에서 {pct(P0['hit30'])}%로 높였으며, "
            f"정맥 제한은 정맥 위 비율을 {pct(P0['on_vein'])}%에서 {pct(B_['on_vein'])}%로 올렸다. 1단계 출력을 입력 채널로 추가하면 "
            f"중앙 거리가 {SG_['median']:.0f}{NB}px로 오히려 늘었는데, 두 채널이 사전학습 인코더의 입력 분포와 다르고 학습 영상이 적은 "
            "점이 원인일 수 있으나 확인하지는 않았다. 히트맵이 간호사 간 기준보다 가까운 것은 세 간호사가 공통으로 고르는 위치를 "
            f"학습하기 때문이며, 개별 간호사보다 낫다는 뜻은 아니다. Hit@60은 팔오금 점도 {pct(F_['hit60'])}%여서 [Fig. 3]과 같이 "
            "차이는 주로 30 px 이내에서 나타난다.")


def imp_text():
    if PROP == BASE:
        return ""
    t = (f"분할 초기화는 R18 기본 구성 대비 Hit@30을 {pct(B_['hit30'])}%에서 {pct(P_['hit30'])}%로, Hit@60을 {pct(B_['hit60'])}%에서 "
         f"{pct(P_['hit60'])}%로 높이고 평균 거리를 {f1(B_['mean'])}{NB}px에서 {f1(P_['mean'])}{NB}px로 줄였다. 중앙 거리는 "
         f"{f1(B_['median'])}{NB}px와 {f1(P_['median'])}{NB}px로 비슷하여, 개선은 멀리 벗어나던 후보가 줄어든 데서 왔다. ImageNet으로 "
         f"초기화한 R34는 Hit@30 {pct(RI_['hit30'])}%로 기본 구성과 비슷하므로, 이득은 인코더 크기가 아니라 분할 과제에서 학습한 "
         "표현에서 온 것으로 보인다.")
    if BS:
        lo, hi = BS["d_hit30_ci"]; mlo, mhi = BS["d_mean_ci"]
        t += (f" 다만 이미지 단위 쌍체 부트스트랩(2,000회)의 95% 구간은 Hit@30 [{100 * lo:+.1f}, {100 * hi:+.1f}]%p, 평균 거리 "
              f"[{mlo:+.1f}, {mhi:+.1f}]{NB}px로 0을 포함하여 유의한 차이로 단정할 수는 없다.")
    return t


p = Paper(TEMPLATE)
TITLE = "로봇 채혈을 위한 근적외선 팔 영상 기반 정맥 분할과 채혈 후보 위치·방향 추정"
ETITLE = ("Near-Infrared Arm Image-Based Vein Segmentation and Venipuncture Candidate "
          "Localization with Orientation Estimation for Robotic Blood Sampling")
ABSTRACT = (
    "채혈 로봇이 근적외선 팔 영상을 활용하려면 정맥 분할에 더해 천자할 정맥 가지와 위치, 그 지점의 혈관 방향을 정해야 한다. "
    "본 연구는 공개 데이터셋 CUBITAL에서 2단계 방법을 제안한다. 1단계 U-Net은 정맥 분할과 팔오금 검출을 함께 수행하고, 2단계 "
    "네트워크는 1단계 가중치로 초기화한 뒤 간호사 세 명의 채혈 위치 표시로 학습하여 후보 히트맵을 예측한다. 후보는 예측 정맥 위로 "
    "제한하고, 주변 정맥 화소의 주축을 혈관 방향으로 쓴다. 간호사 표시 영상이 데이터셋 영상과 같음을 확인하여 해당 참가자를 모두 "
    f"테스트 세트로 분리하였다. 테스트 영상 664장에서 정맥 Dice는 {full['dice']:.3f}이었고, 후보와 간호사 표시의 중앙 거리는 "
    f"{P_['median']:.0f}{NB}px(간호사 간 {H_['median']:.0f}{NB}px, 1920×1080 기준), 30{NB}px 이내 비율은 {pct(P_['hit30'])}%(ResNet-18 기본 구성 "
    f"{pct(B_['hit30'])}%), 간호사 표시 지점에서 국소 혈관 축의 오차 중앙값은 {dv['median']:.1f}°(제안 후보 지점 "
    f"{DC['vein_axis']['median']:.1f}°)였다.")
KEYWORDS = "Venipuncture, Near-Infrared Imaging, Vein Segmentation, Heatmap Regression, Robotic Blood Sampling"
p.set_front(TITLE, ETITLE, "이 종 석^{1}", "Jongseok Lee^{1}", ABSTRACT, KEYWORDS,
            ["1. Undergraduate Student, Department of Computer Science and Engineering, Sejong University, Seoul, Korea"])
p.core(TITLE, "이종석")

# ------------------------------------------------------------------ 1. 서론
p.heading("1. 서  론")
p.body("정맥 채혈은 가장 흔한 침습적 시술이지만, 정맥이 잘 보이지 않는 환자에서는 숙련된 의료진도 천자 위치를 정하기 어렵다. "
       "비만, 어두운 피부색, 나이 등은 정맥의 가시성을 떨어뜨리며[1], 혈관이 가늘고 협조가 어려운 소아에서는 반복 천자가 통증과 "
       "부담으로 이어진다. 근적외선 영상에서는 혈액이 빛을 더 많이 흡수하여 정맥이 어둡게 드러나므로, 정맥 가시화 장치와 채혈 "
       "로봇이 이를 입력으로 사용한다[1-3].", first=True)
p.body("채혈 로봇이 목표 혈관을 정하려면 정맥 분포를 파악하는 데 그치지 않고 여러 가지 중 천자할 구간을 특정해야 한다. 정맥이 "
       "팔꿈치 안쪽에서 두 갈래로 나뉘면, 분할이 정확하더라도 어느 가지의 어느 구간을 고를지는 분할 결과만으로 정해지지 않는다. "
       "CUBITAL[1]은 근적외선 영상에서 정맥을 분할하고 팔오금(antecubital fossa)을 찾았으며 간호사가 표시한 채혈 위치를 검증 자료로 "
       "제공하였다. Cao 등[2]은 분할 결과와 원영상으로 채혈 영역과 각도를 추정하였고, 한국기계연구원[3]도 정맥 영역, 채혈 위치, 바늘 "
       "삽입 방향을 함께 판단하는 AI를 발표하였다. 그러나 혈관 영역의 일치도와 후보 선택의 타당성은 따로 평가할 필요가 있다.")
p.body("본 연구는 근적외선 영상 한 장에서 정맥 마스크, 채혈 후보 위치, 후보 지점의 혈관 방향을 함께 제시하는 2단계 모델을 "
       "제안한다. 위치는 히트맵으로 예측하여 세 간호사의 표시와 비교하고, 방향은 후보를 지나는 영상 평면상의 선분으로 표현한다. "
       "공개 데이터에는 바늘 진행 방향 라벨이 없으므로 혈관 국소 축의 정렬만 평가한다. 또한 간호사 표시 영상이 학습 데이터셋 영상과 "
       "같다는 점을 확인하고, 해당 참가자를 학습에서 제외한 평가 세트를 구성하였다.")

# ------------------------------------------------------------------ 2. 방법
p.heading("2. 제안 방법")
p.figure(os.path.join(FIG, "fig_pipeline.png"), 70)
p.caption("[Fig. 1] 제안 방법의 흐름. 1단계(S1)는 정맥 확률과 팔오금 히트맵을, 2단계(S2)는 영상에서 채혈 후보 히트맵을 "
          "예측한다. 후보는 예측 정맥 위로 제한하며, 출력에 예측 정맥(초록), 후보(노랑), 국소 혈관 축(빨강)을 표시하였다.")
p.sub("2.1 데이터셋과 평가 세트 구성")
p.body("CUBITAL[1]은 5~22세 참가자 1,008명의 양팔을 촬영한 근적외선 영상 2,016장과 배경·팔·정맥 화소 라벨, 팔오금 중심 "
       "좌표로 구성된다. 1920×1080 원본을 512×512로 레터박스 변환한 버전에서 영상이 있는 512×288 영역을 사용하였으며, 정맥 "
       "화소는 전체의 0.37%에 불과하다.", first=True)
p.body("간호사 검증 자료는 세 간호사가 같은 384장에 각자 채혈 지점을 표시한 영상과 그 좌표로 이루어진다. 표시 전 원본이 공개되지 "
       "않아 세 사본에서 표시 화소를 제외한 중앙값으로 원본을 복원하고 데이터셋 2,016장과 엣지 기반 정규화 상관으로 비교한 결과, "
       f"{VP['matched']}장이 데이터셋 영상과 일치하였다(최고 상관 중앙값 {VP['ncc_best_median']:.3f}, 2순위 {VP['ncc_second_median']:.3f}). 입력에는 복원 영상이 아닌 데이터셋 영상을 쓴다. "
       "무작위 분할로는 평가 영상이 학습에 섞이므로, 이 382장의 참가자 332명의 영상 664장을 모두 테스트 세트로 고정하고 나머지 "
       "1,352장을 참가자 단위로 학습 1,216장, 검증 136장으로 나누었다.")
p.sub("2.2 1단계: 정맥 분할과 팔오금 검출")
p.body("1단계는 ImageNet으로 사전학습한 ResNet-34[5] 인코더의 U-Net[4]이다([Fig. 2]). 출력 4채널 중 3채널은 배경·팔·정맥 "
       "분할, 1채널은 팔오금 히트맵이며, 손실은 식 (1)과 같이 클래스 가중 교차 엔트로피(정맥 가중치 3), 정맥의 soft Dice 손실, "
       "팔오금 히트맵(σ=6 px 가우시안 정답)의 focal 손실[6]의 합이다. 팔이 놓인 각도가 영상마다 크게 다르므로 ±180° 회전(50%) "
       "또는 ±20° 회전, 0.55~1.3배 축척, 이동, 좌우 반전과 밝기·대비·흐림·잡음 증강을 적용하였다.", first=True)
p.center_line("*L*_{1} = *L*_{CE} + *L*_{Dice} + 0.1·*L*_{focal}      (1)")
p.figure(os.path.join(FIG, "fig_arch.png"), 70)
p.caption("[Fig. 2] 네트워크 구조(288×512 입력 기준 채널 수와 해상도). 두 단계 모두 ResNet-34 인코더의 U-Net이며 점선은 skip "
          "연결이다. 최종 설정의 S2는 S1의 인코더·디코더 가중치로 초기화한 별도 네트워크이고 출력 헤드만 새로 둔다.")
p.sub("2.3 2단계: 채혈 후보 히트맵")
p.body("2단계의 기본 구성은 영상 *I*에서 채혈 후보 히트맵 *H*_{c}를 출력하는 ResNet-18[5] U-Net이며, 1단계의 정맥 확률과 팔오금 "
       "히트맵을 입력 채널로 추가한 변형도 비교하였다. 정답은 세 간호사의 모든 표시점에 σ=4 px 가우시안을 둔 것으로, 간호사마다 "
       "다른 가지를 고를 수 있음을 여러 봉우리로 표현한다. 라벨이 382장뿐이므로 참가자 단위 5-fold 교차검증으로 학습하고, 각 영상은 "
       "자신을 학습하지 않은 fold의 모델로 예측하였다. 추론 시에는 식 (2)와 같이 예측 정맥 마스크 *M*_{v}를 3 px 팽창한 영역 "
       "*D*(*M*_{v}) 안의 최댓값을 후보로 정한다(정맥 제한).", first=True)
p.center_line("*p*^{*} = argmax_{x} *H*_{c}(*x*)·*D*(*M*_{v})(*x*)      (2)")
p.sub("2.4 후보 지점의 혈관 방향")
p.body("후보 *p*^{*}를 가장 가까운 예측 정맥 화소로 옮긴 뒤, 같은 연결 요소에서 반경 10 px 안의 정맥 화소에 주성분 분석을 적용하여 "
       "첫 번째 주축을 국소 축 *θ*로 정한다. 출력은 *p*^{*}를 지나는 *θ* 방향 선분이며 바늘의 진행 방향은 구분하지 않는다.", first=True)
p.sub("2.5 구조 개선 실험")
p.body("기본 구성의 두 한계를 겨냥하여 구조 변형을 실험하였다. 첫째, 가는 정맥이 분할에서 끊기는 문제를 줄이기 위해 1단계 "
       "디코더를 중첩·조밀 skip 경로를 쓰는 UNet++[7]로 바꾸었다. 둘째, 1단계 출력을 2단계 입력으로 더하면 오히려 정확도가 "
       "떨어졌으므로(3.3절), 출력 대신 1단계가 학습한 표현을 넘겨주도록 2단계를 1단계와 같은 ResNet-34 U-Net으로 만들고 1단계 "
       "가중치로 초기화하였다(이하 분할 초기화). 1단계는 테스트 참가자를 학습하지 않았으므로 누수는 없으며, 인코더 크기의 효과를 "
       "분리하기 위해 같은 구조를 ImageNet 가중치로 초기화한 경우와 비교하였다. 결과에 따라 최종 설정은 U-Net 1단계와 분할 초기화 "
       "2단계로 정하였다.", first=True)

# ------------------------------------------------------------------ 3. 실험
p.heading("3. 실험 결과")
p.sub("3.1 실험 설정 및 평가 지표")
p.body("모든 모델은 PyTorch와 segmentation_models_pytorch로 구현하였고, 기본 실험은 Apple M3 Pro에서, 구조 개선 실험은 NVIDIA "
       "DGX Spark에서 학습하였다. AdamW(학습률 5×10^{-4}, OneCycle), 배치 8, 30 epoch을 사용하였고, 1단계는 검증 정맥 Dice가 가장 "
       "높은 epoch을 택하였으며 추론 시 좌우 반전 평균을 적용하였다.", first=True)
p.body("분할은 테스트 664장의 정맥 Dice, IoU(전체 화소 합산)와 CUBITAL[1]의 간호사 일치율(간호사 표시 화소 중 예측 정맥에 포함되는 비율)로 "
       "평가한다. 위치는 간호사 한 명을 제외하고 나머지 두 명의 표시 중 가장 가까운 점까지의 거리를 1920×1080 기준 화소로 계산하며, "
       "제외된 간호사의 표시로 같은 값을 구해 간호사 간 기준으로 둔다. 비교 방법은 1단계의 팔오금 점과, 예측 정맥의 두께(거리 변환)와 "
       "팔오금 근접도(σ=30 px 가우시안)의 곱이 최대인 점을 고르는 규칙 기반 방법이다. Hit@*r*는 거리 *r* px 이내 비율, 정맥 위 "
       "비율은 후보가 정답 정맥에서 2 px(512 해상도) 이내인 비율이다. 방향은 같은 지점에서 정답 마스크로 구한 국소 축과의 각도 차로 "
       "평가한다.")

p.sub("3.2 정맥 분할")
order = [("full", "U-Net (제안)"), ("unetpp", "UNet++ 디코더"), ("no_dice", "Dice 손실 제외"), ("no_geo", "기하 증강 제외"),
         ("no_pretrain", "사전학습 제외")]
rows = [["설정", "정맥 Dice", "정맥 IoU", "팔 Dice", "팔오금 오차", "간호사 일치"]]
for k, lab in order:
    if k in SEG:
        r = SEG[k]
        rows.append([lab, f3(r["dice"]), f3(r["iou"]), f3(r["arm_dice"]), f"{r['fossa_err_px1080']:.0f}", pct(r["nurse_agree"])])
rows.append(["정답 마스크(참고)", "-", "-", "-", "-", pct(R["nurse_agree_with_gt_mask"])])
p.caption("[Table 1] 1단계 결과(테스트 664장). 팔오금 오차는 중앙값(px, 1920×1080), 간호사 일치는 간호사 표시 화소 중 예측 정맥 "
          "안의 비율(%, 382장)이다.")
p.table(rows, [26, 10, 10, 10, 10, 10], bold_rows=(1,))
p.body(abl_text(), first=True)

p.sub("3.3 채혈 후보 위치")
rows = [["방법", "중앙값", "평균", "Hit@30", "Hit@60", "정맥 위"]]
labs = [(HUMAN, "간호사 간"), (FOSSA, "팔오금 점"), (RULE, "규칙 기반"), (SEGING, "R18 + 분할 채널*"),
        (PROP0, "히트맵 R18"), (BASE, "  + 정맥 제한"), (R34I + " + vein gating", "R34 ImageNet*"),
        (R34S, "R34 분할 초기화"), (R34S + " + vein gating", "+ 정맥 제한(제안)")]
for k, lab in labs:
    if k in L:
        r = L[k]; rows.append([lab, f1(r["median"]), f1(r["mean"]), pct(r["hit30"]), pct(r["hit60"]), pct(r["on_vein"])])
p.caption("[Table 2] 채혈 후보 위치(382장). 거리는 1920×1080 기준 px, 나머지는 %이다. 학습 기반 결과는 5-fold 교차검증의 "
          "fold 밖 예측이다. R18/R34는 히트맵 인코더, *는 정맥 제한 적용 결과이다.")
p.table(rows, [27, 10, 8, 9, 9, 11.5], bold_rows=tuple(i for i, r in enumerate(rows) if r[0].endswith("(제안)")))
p.body(loc_text(), first=True)
if PROP != BASE:
    p.body(imp_text())
p.figure(os.path.join(FIG, "fig_cdf.png"), 58)
p.caption("[Fig. 3] 후보에서 나머지 간호사 표시까지 거리의 누적 분포.")

p.sub("3.4 혈관 방향")
rows = [["축 계산 방식", "중앙값", "평균", "<15°", "<30°", "N"],
        ["팔 주축(PCA)", f1(da["median"]), f1(da["mean"]), pct(da["lt15"]), pct(da["lt30"]), str(da["n"])],
        ["국소 정맥 축 (제안)", f1(dv["median"]), f1(dv["mean"]), pct(dv["lt15"]), pct(dv["lt30"]), str(dv["n"])]]
p.caption("[Table 3] 간호사 표시 지점에서 정답 정맥 국소 축 대비 축 오차(°). <15°, <30°는 비율(%)이다.")
p.table(rows, [28, 10, 10, 9, 9, 8], bold_rows=(2,))
p.body(f"예측 정맥으로 구한 국소 축은 정답 국소 축과 중앙값 {f1(dv['median'])}°, 평균 {f1(dv['mean'])}° 차이를 보였고 "
       f"{pct(dv['lt15'])}%가 15° 이내였다. 팔 주축을 쓰면 중앙값이 {f1(da['median'])}°로 커지는데, 팔오금 부근 정맥은 팔 축과 "
       "비스듬히 지나는 경우가 많기 때문이다. "
       + (f"제안 방법의 후보 지점에서도 중앙값 {f1(DC['vein_axis']['median'])}°(15° 이내 {pct(DC['vein_axis']['lt15'])}%)로 "
          "비슷하였다." if DC else ""), first=True)
p.sub("3.5 정성적 결과")
p.figure(os.path.join(FIG, "fig_qualitative.png"), 66)
p.caption("[Fig. 4] 후보 주변 확대 예. 왼쪽부터 입력, 정답 정맥(빨강)과 세 간호사의 표시, 예측 정맥(초록), 후보 히트맵과 "
          "후보(흰 점) 및 국소 축.")
p.body("첫째 행은 더 뚜렷한 위쪽 굵은 정맥 대신 간호사들이 고른 아래쪽 짧은 정맥에 봉우리가 생겨, 정맥의 크기나 "
       "두께로 정해지지 않는 가지 선택을 히트맵이 학습했음을 보여 준다. 둘째 행은 예측 정맥에 오검출이 있으나 봉우리가 간호사 "
       "표시 위에 모인 예이다. 셋째 행은 간호사들이 한 정맥의 양 끝을 표시하여 후보가 그 사이에 놓인 예로, 거리는 커졌지만 국소 "
       "축은 혈관과 정렬된다.", first=True)

# ------------------------------------------------------------------ 4. 결론
p.heading("4. 결  론")
p.body("본 연구는 근적외선 팔 영상에서 정맥, 채혈 후보 위치, 그 지점의 혈관 방향을 함께 제시하는 2단계 방법을 "
       "제안하였다. 간호사 표시 영상과 학습 영상의 중복을 확인하여 누수 없는 평가 세트를 구성하였고, 정맥 Dice "
       f"{f3(full['dice'])}, 후보 중앙 거리 {P_['median']:.0f}{NB}px(간호사 간 {H_['median']:.0f}{NB}px), Hit@30 {pct(P_['hit30'])}%, "
       f"간호사 표시 지점의 국소 축 오차 중앙값 {f1(dv['median'])}°를 얻었다. 의료진이 고르는 가지와 구간은 분할 결과의 규칙만으로 재현되지 않았고 "
       "간호사 표시로 학습한 히트맵이 이를 보완하였다. 구조 측면에서는 분할 출력을 입력에 넣기보다 분할 가중치로 "
       "초기화하는 편이 나았고, UNet++는 분할만 개선하였다.", first=True)
p.body("한계로, 소아·청소년 중심의 단일 데이터셋과 간호사 3명의 382장 라벨만으로 평가하였고, 바늘 진행 방향, 삽입 각도, 혈관 "
       "깊이는 다루지 못하였으며 실제 로봇 환경에서 검증하지 않았다. 향후 후보를 초음파로 확인해 깊이와 내경을 재는 "
       "연구로 확장하고자 한다.")

p.refs_head()
for r in [
    "[1] E. Salcedo and P. Peñaloza, “Edge AI-based vein detector for efficient venipuncture in the antecubital fossa,” "
    "in Proceedings of the Mexican International Conference on Artificial Intelligence (MICAI), LNCS 14392, pp. 297–314, 2023.",
    "[2] X. Cao et al., “VeniBot: Towards autonomous venipuncture with automatic puncture area and angle regression from "
    "NIR images,” arXiv:2105.12951, 2021.",
    "[3] 한국기계연구원, “AI가 정맥 찾고, 로봇이 바늘 움직여… 채혈 자동화 길 열었다,” 보도자료, 2026년 12월 2일.",
    "[4] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in "
    "Proceedings of MICCAI, pp. 234–241, 2015.",
    "[5] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proceedings of the IEEE "
    "Conference on Computer Vision and Pattern Recognition, pp. 770–778, 2016.",
    "[6] X. Zhou, D. Wang, and P. Krähenbühl, “Objects as points,” arXiv:1904.07850, 2019.",
    "[7] Z. Zhou, M. M. Rahman Siddiquee, N. Tajbakhsh, and J. Liang, “UNet++: A nested U-Net architecture for medical image "
    "segmentation,” in Deep Learning in Medical Image Analysis (DLMIA), LNCS 11045, pp. 3–11, 2018.",
]:
    p.ref(r)

os.makedirs(os.path.dirname(DST), exist_ok=True)
p.save(DST); print("saved", DST)
