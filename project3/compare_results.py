"""논문 수치(outputs/results_reference.json)와 재실행 결과(outputs/results.json)를 항목별로 비교한다.

    python compare_results.py            # 모든 항목
    python compare_results.py --brief    # 논문 본문에 쓴 주요 항목만

results_unetpp_seginit.json 이 있으면 1단계를 UNet++로 바꾼 설정(논문 3.2절)도 함께 비교한다.

거리는 1920×1080 기준 px, 비율은 0~1, 각도는 도(°)이다.
"""
import argparse, json, os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
ap = argparse.ArgumentParser()
ap.add_argument("--brief", action="store_true")
a = ap.parse_args()

ref = json.load(open(os.path.join(OUT, "results_reference.json")))
new = json.load(open(os.path.join(OUT, "results.json")))
PROP, BASE = "Heatmap (image, R34 seg init) + vein gating", "Heatmap (image only) + vein gating"

rows = []
for s_new in new["segmentation"]:
    s_ref = next(s for s in ref["segmentation"] if s["name"] == s_new["name"])
    for k in ["dice", "iou", "arm_dice", "fossa_err_px1080", "nurse_agree", "area_ratio"]:
        if a.brief and (s_new["name"] not in ("full", "unetpp") or k not in ("dice", "iou")):
            continue
        rows.append((f"Table 1 | {s_new['name']} | {k}", s_ref[k], s_new[k]))
for m, v in new["localization"].items():
    if a.brief and m not in (PROP, BASE, "Nurse (held-out) vs other nurses"):
        continue
    for k in ["median", "mean", "hit30", "hit60", "on_vein"]:
        rows.append((f"Table 2 | {m} | {k}", ref["localization"][m][k], v[k]))
for where in ["direction_at_nurse_points", "direction_at_proposed_candidates"]:
    for ax, v in new[where].items():
        if a.brief and ax != "vein_axis":
            continue
        for k in ["median", "mean", "lt15", "lt30"]:
            rows.append((f"Table 3 | {where} | {ax} | {k}", ref[where][ax][k], v[k]))

# 1단계를 UNet++로 바꾼 설정 (논문 3.2절): README 5절에서 만든 results_unetpp_seginit.json 이 있을 때만
uref, unew = (os.path.join(OUT, f) for f in ("results_unetpp_seginit_reference.json", "results_unetpp_seginit.json"))
if os.path.exists(uref) and os.path.exists(unew):
    ur, un = json.load(open(uref)), json.load(open(unew))
    for k in ["median", "mean", "hit30", "hit60", "on_vein"]:
        rows.append((f"UNet++ stage1 | {PROP} | {k}", ur["localization"][PROP][k], un["localization"][PROP][k]))
    for k in ["median", "mean", "lt15", "lt30"]:
        rows.append((f"UNet++ stage1 | direction_at_proposed_candidates | vein_axis | {k}",
                     ur["direction_at_proposed_candidates"]["vein_axis"][k], un["direction_at_proposed_candidates"]["vein_axis"][k]))

w = max(len(r[0]) for r in rows)
print(f"{'항목':<{w}}  {'논문':>10}  {'재실행':>10}  {'차이':>8}")
for name, x, y in rows:
    print(f"{name:<{w}}  {x:>10.4f}  {y:>10.4f}  {y - x:>+8.4f}")
for k in ["d_hit30_ci", "d_mean_ci"]:
    print(f"bootstrap {k}: 논문 {ref['bootstrap_prop_vs_base'][k]}  재실행 {new['bootstrap_prop_vs_base'][k]}")
md = max(abs(y - x) for _, x, y in rows)
print(f"\n{len(rows)}개 항목, 최대 절대 차이 {md:.6f}")
