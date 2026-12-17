# -*- coding: utf-8 -*-
"""
Revision Step 5. 2025 시간적 검증의 본 평가 (모델 학습 없음)
==========================================================================================
입력 : Step 4의 Step4_predictions_2025.csv
       (y, 설계변수 signgu_code·kstrata·SPOT_NO·wt_p, 하위집단 age_10·sex·income,
        26개 모델의 예측확률 p__<변수조합>__<알고리즘>)

리뷰어 대응
  R1-4  : 복합표본 무시 / 군집 부트스트랩 / 가중 성능
          → 시군구 단위 군집 부트스트랩 95% CI, 가중치(wt_p) 반영 성능 병기
  R1-6(Minor): 보정 절편·기울기 CI, 평활 보정곡선
          → 부트스트랩 CI + 제한삼차스플라인(로지스틱) 평활 보정곡선과 10분위 점
  R1-1, R2-3 : 활용 맥락 → DCA, "100명당 불필요한 조치 감소 수", 치료-전원(treat-all) 대비
  R1-5(Minor): 임계값별 민감도·특이도·PPV·NPV·양성판정 비율
  R1-2  : 단순 비교기준 대비 차이(쌍대 부트스트랩 CI)
  R2-4  : 메인 모델의 2025 결과(AUROC CI, Brier, 보정 절편·기울기, 보정곡선, DCA)를 한 번에
  R2-5  : 개인변수만 모델 vs 지역지표 포함 모델 (판별·보정·순이익 차이와 CI)
  (기존 A5) 하위집단(연령·성별·소득) 성능
  R1(Minor 10): 공정성 — 연령·성별·소득 외에 동/읍·면(도시·농촌), 주택유형(일반주택·아파트) 하위집단 추가
               (두 변수는 모델 예측변수가 아님; Step 4 summary 모드로 예측파일에 포함)

부트스트랩 방식
  - 시군구(signgu_code)를 복원추출 → 뽑힌 횟수를 그 시군구 응답자의 가중치로 사용
    (자료를 복사하지 않고 가중치만 바꾸므로 빠름)
  - 같은 부트스트랩 표본에서 모든 모델을 계산 → 모델 간 차이의 CI(쌍대 비교)가 자동으로 나옴
  - 비가중(주 결과)과 가중(wt_p × 부트스트랩 가중치)을 같은 표본에서 함께 계산
  - 95% CI = 백분위수(2.5%, 97.5%)

예상 소요시간 (4코어 PC, B=1000): 약 40–80분  →  먼저 MODE="quick"(B=50, 몇 분)으로 오류 없는지 확인 권장
실행 모드
  python step5_temporal_validation.py quick     : B=50 점검용
  python step5_temporal_validation.py full      : B=1000 전체 (Table 1–2, Fig. 2–3, Table S5–S9)
  python step5_temporal_validation.py subgroup  : 하위집단(Table S8)만 B=1000으로 계산 → Step5_subgroups.xlsx
     (부트스트랩 난수 순서가 full과 같아 기존 하위집단 결과가 그대로 재현됨)
출력 (OUT_DIR)
  - Step5_results.xlsx : 시트별 결과 (아래 save_excel 참고)
  - Fig_calibration.png/.pdf, Fig_DCA.png/.pdf (300 dpi)
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix, build_design_matrices
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ======================================================================================
# 0. 설정
# ======================================================================================
MODE = "full"                       # "quick"(B=50, 점검용) → "full"(B=1000, 최종); "subgroup"(하위집단만)
if len(sys.argv) > 1:
    MODE = sys.argv[1]
B = 50 if MODE == "quick" else 1000
SEED = 2025

BASE_DIR = "path/to/output/"
PRED_FILE = BASE_DIR + "Step4_FinalModels/Step4_predictions_2025.csv"
OUT_DIR = BASE_DIR + "Step5_Evaluation/" + ("quick/" if MODE == "quick" else "")
os.makedirs(OUT_DIR, exist_ok=True)

MAIN = "Practical__CatBoost"                      # 메인 모델
THRESHOLDS_DCA = np.round(np.arange(0.01, 0.701, 0.01), 2)   # DCA 곡선용 임계확률
THRESHOLDS_KEY = [0.1, 0.2, 0.3, 0.4, 0.5]                  # 표로 보고할 임계확률 (CI 포함)
THRESHOLDS_CLS = [0.2, 0.3, 0.4, 0.5]                       # 민감도·특이도 등 보고 임계값

# 쌍대 비교(차이와 CI): (비교 모델, 기준 모델)
COMPARISONS = (
    # 겹침 분석: 같은 알고리즘 안에서 변수조합 비교 (기준 = Practical)
    [(f"{fs}__{alg}", f"Practical__{alg}")
     for alg in ("CatBoost", "Logistic")
     for fs in ("Full", "Practical_minus_SRH", "Practical_minus_SRH_LS", "Restricted",
                "Restricted_minus_MHC_HC", "Individual_only")]
    # 알고리즘 비교: Practical 안에서 각 알고리즘 vs CatBoost
    + [(f"Practical__{a}", MAIN) for a in ("Logistic", "Lasso", "ElasticNet", "NaiveBayes", "CART",
                                           "RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "MLP")]
    # 단순 비교기준 vs 메인
    + [(f"{b}__Logistic", MAIN) for b in ("Bench_SRH", "Bench_Age", "Bench_SRH_Age_Sex")]
)

# 그림에 넣을 모델 (색은 고정 순서로 배정 — 검증된 기본 팔레트 1~6번 슬롯)
PLOT_MODELS = [
    (MAIN, "Practical, CatBoost (main)", "#257de0", "-"),
    ("Practical__Logistic", "Practical, logistic regression", "#f47230", "--"),
    ("Individual_only__CatBoost", "Individual-only, CatBoost", "#00b894", "-."),
    ("Restricted__CatBoost", "Restricted, CatBoost", "#6a4ce2", ":"),
    ("Bench_SRH_Age_Sex__Logistic", "SRH + age + sex, logistic", "#f2a600", (0, (5, 1, 1, 1))),
]

# ======================================================================================
# 1. 빠른 가중 지표 함수 (가중치 w: 부트스트랩 횟수 × 조사가중치)
# ======================================================================================
def prep_model(p):
    """모델별로 한 번만 계산: 동점 처리용 순위 그룹, logit"""
    uniq, gid = np.unique(p, return_inverse=True)       # 예측값 오름차순 그룹 번호
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {"p": p, "gid": gid, "K": len(uniq), "lp": np.log(pc / (1 - pc))}

def auc_w(m, y, w):
    """가중 AUROC (Mann–Whitney, 동점 0.5 처리) — O(n)"""
    pos = np.bincount(m["gid"], weights=w * y, minlength=m["K"])
    neg = np.bincount(m["gid"], weights=w * (1 - y), minlength=m["K"])
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))

def _loglik(eta, y, w):
    """가중 로그우도 (수치적으로 안전한 형태)"""
    return float(np.sum(w * (y * eta - np.logaddexp(0, eta))))

def citl_w(lp, y, w, it=50):
    """보정 절편(calibration-in-the-large): logit(P(y)) = a + offset(lp) 의 a
       감쇠 Newton(step-halving): 로그우도가 줄어들면 보폭을 절반으로 줄여 발산 방지"""
    a = 0.0; ll = _loglik(a + lp, y, w)
    for _ in range(it):
        mu = 1 / (1 + np.exp(-np.clip(a + lp, -30, 30)))
        g = np.sum(w * (y - mu)); h = np.sum(w * mu * (1 - mu))
        if h <= 0: break
        step = g / h
        for _ in range(30):
            ll_new = _loglik(a + step + lp, y, w)
            if ll_new >= ll - 1e-10: break
            step /= 2
        a += step; ll = ll_new
        if abs(step) < 1e-8: break
    return a

def slope_w(lp, y, w, it=50):
    """보정 기울기: logit(P(y)) = a + b·lp 의 b
       감쇠 Newton(step-halving). 예측이 극단적인 모델(예: Naive Bayes, 기울기 ≈ 0.3)에서
       일반 Newton은 b=1에서 출발하면 발산하므로(→ Singular matrix 오류), 로그우도가
       증가할 때까지 보폭을 절반씩 줄인다."""
    a, b = 0.0, 1.0; ll = _loglik(a + b * lp, y, w)
    for _ in range(it):
        mu = 1 / (1 + np.exp(-np.clip(a + b * lp, -30, 30)))
        r = w * (y - mu); v = w * mu * (1 - mu)
        g = np.array([r.sum(), (r * lp).sum()])
        H = np.array([[v.sum(), (v * lp).sum()], [(v * lp).sum(), (v * lp * lp).sum()]])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        for _ in range(30):
            ll_new = _loglik(a + step[0] + (b + step[1]) * lp, y, w)
            if ll_new >= ll - 1e-10: break
            step = step / 2
        a += step[0]; b += step[1]; ll = ll_new
        if np.abs(step).max() < 1e-8: break
    return b

def net_benefit(p, y, w, thresholds):
    """순이익 NB = TP/N − FP/N × pt/(1−pt)"""
    W = w.sum(); out = []
    for t in thresholds:
        flag = p >= t
        tp = np.sum(w * flag * y); fp = np.sum(w * flag * (1 - y))
        out.append(tp / W - fp / W * t / (1 - t))
    return np.array(out)

def nb_treat_all(y, w, thresholds):
    prev = np.sum(w * y) / w.sum()
    return np.array([prev - (1 - prev) * t / (1 - t) for t in thresholds])

def metrics_w(m, y, w):
    """한 모델·한 가중치에서의 주요 지표"""
    p = m["p"]; W = w.sum()
    out = {"AUROC": auc_w(m, y, w),
           "Brier": float(np.sum(w * (p - y) ** 2) / W),
           "CITL": citl_w(m["lp"], y, w),
           "Slope": slope_w(m["lp"], y, w),
           "OE": float(np.sum(w * y) / np.sum(w * p))}
    nb = net_benefit(p, y, w, THRESHOLDS_KEY)
    for t, v in zip(THRESHOLDS_KEY, nb):
        out[f"NB_{t}"] = float(v)
    return out

def class_metrics(p, y, w, t):
    """임계값 t에서 민감도·특이도·PPV·NPV·양성판정 비율"""
    f = p >= t
    tp = np.sum(w * f * y); fp = np.sum(w * f * (1 - y))
    fn = np.sum(w * (~f) * y); tn = np.sum(w * (~f) * (1 - y))
    return {"Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp),
            "PPV": tp / (tp + fp) if tp + fp > 0 else np.nan,
            "NPV": tn / (tn + fn) if tn + fn > 0 else np.nan,
            "Flagged_pct": 100 * (tp + fp) / (tp + fp + fn + tn)}

# ======================================================================================
# 2. 자료
# ======================================================================================
def load():
    d = pd.read_csv(PRED_FILE, encoding="utf-8-sig", dtype={"signgu_code": str, "age_10": str, "income": str})
    pcols = [c for c in d.columns if c.startswith("p__")]
    bad = [c for c in pcols if d[c].isna().any()]
    assert not bad, f"예측확률에 결측이 있습니다: {bad}"
    models = {c[3:]: prep_model(d[c].to_numpy(float)) for c in pcols}
    y = d["y"].to_numpy(float)
    wt = d["wt_p"].to_numpy(float)
    _, cl = np.unique(d["signgu_code"], return_inverse=True)     # 시군구 번호 0..G-1
    print(f"n={len(y):,}, 유병률={y.mean():.4f} (가중 {np.sum(wt*y)/wt.sum():.4f}), "
          f"시군구 {cl.max()+1}개, 모델 {len(models)}개, B={B}")
    return d, y, wt, cl, models

# 하위집단 정의 (메인 모델) — 원 자료의 코드값에 맞춤
def subgroups(d):
    sg = {}
    for lv, lab in [("30-39", "30–39"), ("40-49", "40–49"), ("50-59", "50–59"), ("60-69", "60–69"), ("70+", "≥70")]:
        sg[("Age group", lab)] = (d["age_10"].astype(str).str.strip() == lv).to_numpy()
    sx = pd.to_numeric(d["sex"], errors="coerce")
    sg[("Sex", "Male")] = (sx == 1).to_numpy(); sg[("Sex", "Female")] = (sx == 2).to_numpy()
    for lv, lab in [("2M_less", "< 2M KRW"), ("2M-4M", "2M–4M KRW"), ("4M-6M", "4M–6M KRW"), ("6M+", "≥ 6M KRW")]:
        sg[("Household income", lab)] = (d["income"].astype(str).str.strip() == lv).to_numpy()
    # 도시·농촌 (dong_ty_code: 1 동, 2 읍·면), 주택유형 (house_ty_code: 1 일반주택, 2 아파트) — 모델 예측변수 아님
    for v in ("dong_ty_code", "house_ty_code"):
        assert v in d.columns, (f"{v}가 예측파일에 없습니다. Step 4를 'summary' 모드로 다시 실행해 "
                                f"예측파일을 새로 만드세요 (모델 재학습 없음).")
    dg = pd.to_numeric(d["dong_ty_code"], errors="coerce")
    sg[("Area", "Urban (dong)")] = (dg == 1).to_numpy(); sg[("Area", "Rural (eup/myeon)")] = (dg == 2).to_numpy()
    ht = pd.to_numeric(d["house_ty_code"], errors="coerce")
    sg[("Housing type", "Non-apartment")] = (ht == 1).to_numpy(); sg[("Housing type", "Apartment")] = (ht == 2).to_numpy()
    for k, v in sg.items():
        assert v.sum() > 0, f"하위집단 {k}에 해당자가 없습니다. 코드값을 확인하세요."
    for var in ("Area", "Housing type"):
        tot = sum(int(v.sum()) for k, v in sg.items() if k[0] == var)
        print(f"  {var}: 하위집단 합계 {tot:,} / 전체 {len(d):,}" + ("" if tot == len(d) else "  ← 코드값 확인 필요"))
    return sg

def run_subgroup_bootstrap(y, cl, models, sg):
    """하위집단만 계산. 난수 사용 순서가 run_bootstrap과 같아 같은 부트스트랩 표본이 재현됨."""
    G = cl.max() + 1
    rng = np.random.default_rng(SEED)
    ones = np.ones_like(y)
    point_sg = {k: metrics_w(models[MAIN], y, ones * m) for k, m in sg.items()}
    reps_sg = {k: [] for k in sg}
    t0 = time.time()
    for b in range(B):
        cnt = np.bincount(rng.integers(0, G, G), minlength=G)
        wb = cnt[cl].astype(float)
        for k, m in sg.items():
            reps_sg[k].append(metrics_w(models[MAIN], y, wb * m))
        if (b + 1) % max(1, B // 20) == 0:
            el = time.time() - t0
            print(f"  bootstrap {b+1}/{B}  경과 {el/60:.1f}분, 남은 예상 {el/(b+1)*(B-b-1)/60:.1f}분", flush=True)
    return point_sg, {k: pd.DataFrame(v) for k, v in reps_sg.items()}

def subgroup_table(y, sg, point_sg, reps_sg):
    rows = []
    for k, m in sg.items():
        r = {"Variable": k[0], "Level": k[1], "n": int(m.sum()), "Prevalence": float(y[m].mean())}
        for mtr in ["AUROC", "Brier", "CITL", "Slope", "OE"]:
            lo, hi = ci(reps_sg[k][mtr]); r[mtr] = point_sg[k][mtr]; r[f"{mtr}_lo"] = lo; r[f"{mtr}_hi"] = hi
        rows.append(r)
    return pd.DataFrame(rows)

# ======================================================================================
# 3. 부트스트랩
# ======================================================================================
def run_bootstrap(d, y, wt, cl, models, sg):
    G = cl.max() + 1
    rng = np.random.default_rng(SEED)
    ones = np.ones_like(y)
    names = list(models)

    # --- 점추정 (원 표본) ---
    point = {(n, wtype): metrics_w(models[n], y, w) for n in names
             for wtype, w in (("Unweighted", ones), ("Weighted", wt))}
    point_all = {wtype: nb_treat_all(y, w, THRESHOLDS_KEY) for wtype, w in (("Unweighted", ones), ("Weighted", wt))}
    point_sg = {k: metrics_w(models[MAIN], y, ones * m) for k, m in sg.items()}
    point_cls = {(n, t): class_metrics(models[n]["p"], y, ones, t)
                 for n in (MAIN, "Practical__Logistic") for t in THRESHOLDS_CLS}

    # --- 반복 ---
    reps = {key: [] for key in point}
    reps_all = {k: [] for k in point_all}
    reps_sg = {k: [] for k in sg}
    reps_cls = {k: [] for k in point_cls}
    t0 = time.time()
    for b in range(B):
        cnt = np.bincount(rng.integers(0, G, G), minlength=G)     # 시군구 복원추출 횟수
        wb = cnt[cl].astype(float)                                 # 응답자별 부트스트랩 가중치
        for wtype, w in (("Unweighted", wb), ("Weighted", wb * wt)):
            for n in names:
                reps[(n, wtype)].append(metrics_w(models[n], y, w))
            reps_all[wtype].append(nb_treat_all(y, w, THRESHOLDS_KEY))
        for k, m in sg.items():
            reps_sg[k].append(metrics_w(models[MAIN], y, wb * m))
        for (n, t) in point_cls:
            reps_cls[(n, t)].append(class_metrics(models[n]["p"], y, wb, t))
        if (b + 1) % max(1, B // 20) == 0:
            el = time.time() - t0
            print(f"  bootstrap {b+1}/{B}  경과 {el/60:.1f}분, 남은 예상 {el/(b+1)*(B-b-1)/60:.1f}분", flush=True)
    to_df = lambda lst: pd.DataFrame(lst)
    return (point, {k: to_df(v) for k, v in reps.items()}, point_all,
            {k: np.vstack(v) for k, v in reps_all.items()},
            point_sg, {k: to_df(v) for k, v in reps_sg.items()},
            point_cls, {k: to_df(v) for k, v in reps_cls.items()})

def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return np.percentile(x, 2.5), np.percentile(x, 97.5)

# ======================================================================================
# 4. 결과표
# ======================================================================================
METRICS = ["AUROC", "Brier", "CITL", "Slope", "OE"]

def perf_table(point, reps, wtype):
    rows = []
    for (n, wt_) in point:
        if wt_ != wtype: continue
        fs, alg = n.split("__")
        r = {"Model": n, "FeatureSet": fs, "Algorithm": alg}
        for mtr in METRICS:
            lo, hi = ci(reps[(n, wtype)][mtr])
            r[mtr] = point[(n, wtype)][mtr]; r[f"{mtr}_lo"] = lo; r[f"{mtr}_hi"] = hi
        rows.append(r)
    return pd.DataFrame(rows)

def diff_table(point, reps, wtype="Unweighted"):
    rows = []
    for a, b in COMPARISONS:
        if (a, wtype) not in point or (b, wtype) not in point: continue
        r = {"Model": a, "Reference": b}
        for mtr in ("AUROC", "Brier") + tuple(f"NB_{t}" for t in THRESHOLDS_KEY):
            dd = reps[(a, wtype)][mtr].to_numpy() - reps[(b, wtype)][mtr].to_numpy()
            lo, hi = ci(dd)
            r[f"d{mtr}"] = point[(a, wtype)][mtr] - point[(b, wtype)][mtr]
            r[f"d{mtr}_lo"], r[f"d{mtr}_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)

def dca_key_table(point, reps, point_all, reps_all, wtype="Unweighted"):
    """임계값별 NB(CI), treat-all 대비 '100명당 불필요한 조치 감소 수'(CI)"""
    rows = []
    odds = np.array([t / (1 - t) for t in THRESHOLDS_KEY])
    for n, lab, *_ in PLOT_MODELS:
        for j, t in enumerate(THRESHOLDS_KEY):
            nb = reps[(n, wtype)][f"NB_{t}"].to_numpy()
            nb_all = reps_all[wtype][:, j]
            # (1) 표준 정의(Vickers): treat-all 대비 '100명당 순 불필요 조치 감소 수'
            red_all = (nb - nb_all) / odds[j] * 100
            # (2) 참고: treat-all·treat-none 중 나은 쪽 대비 (높은 임계값에서는 treat-none이 기준)
            red_best = (nb - np.maximum(nb_all, 0)) / odds[j] * 100
            p_nb = point[(n, wtype)][f"NB_{t}"]
            rows.append({"Model": n, "Label": lab, "Threshold": t, "NB": p_nb,
                         "NB_lo": ci(nb)[0], "NB_hi": ci(nb)[1],
                         "NB_treat_all": point_all[wtype][j],
                         "Avoided_per100_vs_treat_all": (p_nb - point_all[wtype][j]) / odds[j] * 100,
                         "AvAll_lo": ci(red_all)[0], "AvAll_hi": ci(red_all)[1],
                         "Avoided_per100_vs_best_default": (p_nb - max(point_all[wtype][j], 0)) / odds[j] * 100,
                         "AvBest_lo": ci(red_best)[0], "AvBest_hi": ci(red_best)[1]})
    return pd.DataFrame(rows)

def dca_curve_table(d, y, wt, models):
    rows = []
    for wtype, w in (("Unweighted", np.ones_like(y)), ("Weighted", wt)):
        allnb = nb_treat_all(y, w, THRESHOLDS_DCA)
        for n, m in models.items():
            nb = net_benefit(m["p"], y, w, THRESHOLDS_DCA)
            rows += [{"Weight": wtype, "Model": n, "Threshold": t, "NB": v} for t, v in zip(THRESHOLDS_DCA, nb)]
        rows += [{"Weight": wtype, "Model": "Treat_all", "Threshold": t, "NB": v} for t, v in zip(THRESHOLDS_DCA, allnb)]
        rows += [{"Weight": wtype, "Model": "Treat_none", "Threshold": t, "NB": 0.0} for t in THRESHOLDS_DCA]
    return pd.DataFrame(rows)

# ======================================================================================
# 5. 보정곡선 (평활: logit(p)의 제한삼차스플라인 로지스틱, 95% 신뢰대) + 10분위 점
# ======================================================================================
def smooth_calibration(p, y, df=4, ngrid=200):
    pc = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(pc / (1 - pc))
    X = dmatrix(f"cr(x, df={df})", {"x": lp}, return_type="dataframe")
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    lo_p, hi_p = np.percentile(p, [0.5, 99.5])
    grid = np.linspace(lo_p, hi_p, ngrid); lg = np.log(grid / (1 - grid))
    Xg = build_design_matrices([X.design_info], {"x": lg}, return_type="dataframe")[0]
    sf = fit.get_prediction(Xg).summary_frame()
    return grid, sf["mean"].to_numpy(), sf["mean_ci_lower"].to_numpy(), sf["mean_ci_upper"].to_numpy()

def decile_points(p, y, q=10):
    b = pd.qcut(p, q, labels=False, duplicates="drop")
    g = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b")
    return g.p.mean().to_numpy(), g.y.mean().to_numpy(), g.size().to_numpy()

def plot_calibration(y, models):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    # (a) 메인 모델: 평활곡선 + 95% 신뢰대 + 10분위 점 + 예측분포
    ax = axes[0]; p = models[MAIN]["p"]
    g, mu, lo, hi = smooth_calibration(p, y)
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="Ideal")
    ax.fill_between(g, lo, hi, color="#257de0", alpha=0.18, lw=0)
    ax.plot(g, mu, color="#257de0", lw=2, label="Smoothed calibration (95% CI)")
    xp, yp, _ = decile_points(p, y)
    ax.plot(xp, yp, "o", ms=6, mfc="white", mec="#257de0", mew=1.5, label="Deciles of predicted risk")
    ax2 = ax.twinx(); ax2.hist(p, bins=50, range=(0, 1), color="#bbbbbb", alpha=0.6)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 5); ax2.set_yticks([])
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability", ylabel="Observed proportion",
           title="(a) Main model: Practical feature set, CatBoost")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    # (b) 비교 모델들의 평활곡선
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="Ideal")
    for n, lab, col, ls in PLOT_MODELS:
        if n not in models: continue
        g, mu, _, _ = smooth_calibration(models[n]["p"], y)
        ax.plot(g, mu, color=col, lw=2, ls=ls, label=lab)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability", ylabel="Observed proportion",
           title="(b) Comparison models (smoothed)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    for a in axes:
        a.grid(color="#eeeeee", lw=0.6); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR + f"Fig_calibration.{ext}", dpi=300)
    plt.close(fig)

def plot_dca(dca):
    d = dca[dca.Weight == "Unweighted"]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for n, lab, col, ls in PLOT_MODELS:
        s = d[d.Model == n]
        if len(s): ax.plot(s.Threshold, s.NB, color=col, lw=2, ls=ls, label=lab)
    s = d[d.Model == "Treat_all"]; ax.plot(s.Threshold, s.NB, color="#666666", lw=1.2, ls="--", label="Treat all")
    ax.axhline(0, color="#191919", lw=1, label="Treat none")
    top = d[d.Model != "Treat_all"].NB.max()
    ax.set(xlim=(0, 0.7), ylim=(-0.05, top * 1.1), xlabel="Threshold probability", ylabel="Net benefit",
           title="Decision curves, 2025 KCHS temporal validation")
    ax.grid(color="#eeeeee", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR + f"Fig_DCA.{ext}", dpi=300)
    plt.close(fig)

# ======================================================================================
# 6. 저장
# ======================================================================================
def save_excel(d, y, wt, models, res, sg):
    point, reps, point_all, reps_all, point_sg, reps_sg, point_cls, reps_cls = res
    perf_u, perf_w = perf_table(point, reps, "Unweighted"), perf_table(point, reps, "Weighted")
    diff = diff_table(point, reps)
    dkey = dca_key_table(point, reps, point_all, reps_all)
    dcurve = dca_curve_table(d, y, wt, models)
    # 하위집단
    sgdf = subgroup_table(y, sg, point_sg, reps_sg)
    # 임계값별 분류지표
    crows = []
    for (n, t), v in point_cls.items():
        r = {"Model": n, "Threshold": t}
        for mtr, val in v.items():
            lo, hi = ci(reps_cls[(n, t)][mtr]); r[mtr] = val; r[f"{mtr}_lo"] = lo; r[f"{mtr}_hi"] = hi
        crows.append(r)
    cdf = pd.DataFrame(crows)
    # 보정 10분위 (주요 모델)
    drows = []
    for n, lab, *_ in PLOT_MODELS:
        xp, yp, nn = decile_points(models[n]["p"], y)
        drows += [{"Model": n, "Decile": i + 1, "Mean_predicted": a, "Observed": b_, "n": c}
                  for i, (a, b_, c) in enumerate(zip(xp, yp, nn))]
    # 개요
    info = pd.DataFrame({"Item": ["n (2025)", "Observed prevalence (unweighted)", "Observed prevalence (weighted, wt_p)",
                                  "Districts (clusters)", "Bootstrap replicates", "Bootstrap unit", "CI method", "Seed"],
                         "Value": [len(y), y.mean(), np.sum(wt * y) / wt.sum(), int(len(np.unique(d.signgu_code))),
                                   B, "District (signgu_code), resampled with replacement",
                                   "Percentile (2.5th, 97.5th)", SEED]})
    with pd.ExcelWriter(OUT_DIR + "Step5_results.xlsx") as w:
        info.to_excel(w, sheet_name="Info", index=False)
        perf_u.to_excel(w, sheet_name="Perf_unweighted", index=False)
        perf_w.to_excel(w, sheet_name="Perf_weighted", index=False)
        diff.to_excel(w, sheet_name="Paired_differences", index=False)
        dkey.to_excel(w, sheet_name="DCA_key_thresholds", index=False)
        cdf.to_excel(w, sheet_name="Threshold_metrics", index=False)
        sgdf.to_excel(w, sheet_name="Subgroups_main", index=False)
        pd.DataFrame(drows).to_excel(w, sheet_name="Calibration_deciles", index=False)
        dcurve.to_excel(w, sheet_name="DCA_curves", index=False)
    return perf_u, diff, dkey

# ======================================================================================
if __name__ == "__main__":
    d, y, wt, cl, models = load()
    assert MAIN in models, f"{MAIN} 예측확률이 없습니다."
    sg = subgroups(d)
    if MODE == "subgroup":                                   # 하위집단(Table S8)만 다시 계산
        point_sg, reps_sg = run_subgroup_bootstrap(y, cl, models, sg)
        sgdf = subgroup_table(y, sg, point_sg, reps_sg)
        sgdf.to_excel(OUT_DIR + "Step5_subgroups.xlsx", sheet_name="Subgroups_main", index=False)
        pd.set_option("display.width", 220)
        print(sgdf[["Variable", "Level", "n", "Prevalence", "AUROC", "AUROC_lo", "AUROC_hi", "Slope",
                    "OE", "OE_lo", "OE_hi"]].round(3).to_string(index=False))
        print("\n저장 완료:", OUT_DIR + "Step5_subgroups.xlsx")
        sys.exit(0)
    res = run_bootstrap(d, y, wt, cl, models, sg)
    perf_u, diff, dkey = save_excel(d, y, wt, models, res, sg)
    plot_calibration(y, models)
    plot_dca(dca_curve_table(d, y, wt, models))
    pd.set_option("display.width", 220)
    print(perf_u[perf_u.Model == MAIN][["Model", "AUROC", "AUROC_lo", "AUROC_hi", "Brier", "CITL", "CITL_lo",
                                        "CITL_hi", "Slope", "Slope_lo", "Slope_hi"]].round(4).to_string(index=False))
    print("\n저장 완료:", OUT_DIR)
