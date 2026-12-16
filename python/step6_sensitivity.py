# -*- coding: utf-8 -*-
"""
Revision Step 6. 민감도 분석 (새 메인 모델 기준으로 재실행 + 다중대체 추가)
==========================================================================================
메인 모델 = Practical 변수 × CatBoost, 리샘플링 없음, Step 4에서 2024 전체로 정한 하이퍼파라미터.
아래 세 분석 모두 이 하이퍼파라미터를 그대로 사용(재튜닝 없음)하고, 2024로 학습 → 2025에서 평가한다.

[A2] 결과변수 대안 정의 (기존 A2 재실행; QLR·측정 관점의 예상 지적 + R1-3 겹침 우려)
     Main : 5개 영역 중 하나라도 문제 (= EQ_5D_bin, 일치율 확인)
     Alt1 : 2개 이상 영역에서 문제 (더 엄격한 정의)
     Alt2 : 불안/우울 영역을 뺀 4개 영역 중 하나라도 문제
            → 결과에서 정신건강 영역을 빼도 예측력이 유지되는지(동어반복 우려 점검)
              Alt2는 Full(우울증상 포함) 모델도 함께 비교
     Dim  : 5개 영역 각각
     각 정의마다 CatBoost와 로지스틱을 함께 적합

[A3] 클래스 불균형 처리 (기존 A3 재실행; R1-5)
     (1) 리샘플링 없음 (메인)
     (2) SMOTE (원 분석 방식)
     (3) SMOTE + 0/1 반올림 (합성 표본을 실제 자료와 구별 불가능하게)
     (4) SMOTE + 사전확률 보정 (prior correction; 확률만 변환)
     (5) Class weight (Balanced)

[MI] 결측자료 다중대체 민감도 (R1-6: "complete-case 분석만으로 충분한가")
     - 제외자를 포함한 전체 자료(R_df24_all, R_df25_all)에서 연쇄방정식 다중대체(M=5)
       (범주형 변수 → (다항)로지스틱 회귀로 범주를 확률적으로 추출, 대체 모형에 결과변수 포함,
        모수 불확실성 반영을 위해 매번 관측자료의 부트스트랩 표본으로 대체 모형 적합)
     - 결과변수가 결측이던 사람은 대체 후 분석에서 제외 (multiple imputation, then deletion)
     - (a) 대체된 2024 전체로 학습 → 대체된 2025 전체에서 평가
       (b) 메인 모델(complete-case 학습)을 대체된 2025 전체에 적용
       (c) (b) 중 원래 제외되었던 사람(결측이 있던 사람)만의 성능
     - 결합: Rubin 규칙 (대체 내 분산 = 시군구 군집 부트스트랩 분산)

성능 지표와 CI: Step 5와 같은 시군구 단위 군집 부트스트랩(A2·A3: B=500, MI: 대체마다 B=200)

예상 소요시간 (4코어): A2 약 30–40분, A3 약 10–15분, MI 약 15–20분  → 합계 약 1시간
                     (아래 RUN_* 스위치로 부분 실행 가능; 'quick'으로 먼저 점검 권장)
출력: Step6_Sensitivity/Step6_results.xlsx, Fig_A3_calibration.png
"""
import os, sys, time, pickle, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix, build_design_matrices
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ======================================================================================
# 0. 설정
# ======================================================================================
RUN_A2, RUN_A3, RUN_MI = True, True, True
QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"   # 점검용: 부트스트랩·대체 횟수 축소

RAW = "path/to/KCHS_data/"
F24, F25 = RAW + "r_df24.sas7bdat", RAW + "r_df25.sas7bdat"                 # 분석대상(complete case)
F24_ALL, F25_ALL = RAW + "r_df24_all.sas7bdat", RAW + "r_df25_all.sas7bdat"  # 제외자 포함 전체 (MI용)
BASE = "path/to/output/"
STEP4_MODELS = BASE + "Step4_FinalModels/models/"
OUT_DIR = BASE + "Step6_Sensitivity/" + ("quick/" if QUICK else "")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
N_CORES = 4
B_BOOT = 30 if QUICK else 500
B_BOOT_MI = 20 if QUICK else 200
M_IMP = 2 if QUICK else 5
MICE_CYCLES = 2 if QUICK else 5
MICE_FIT_MAX = 60000        # 대체 모형 적합에 쓸 부트스트랩 표본 크기 상한(속도)

EQ5D_DIMS = {"Mobility": "qoc_01z1", "SelfCare": "qoc_02z1", "UsualActivities": "qoc_03z1",
             "PainDiscomfort": "qoc_04z1", "AnxietyDepression": "qoc_05z1"}

# ======================================================================================
# 1. 변수 정의 (Step 3·4와 동일)
# ======================================================================================
REGIONAL_BIN = ["c_Suicide", "c_Hyper", "c_Diab", "c_Park", "c_Sports", "c_Culture"]
INDIV_BIN = ["sm_a0100", "SHS_home", "SHS_exp_home", "SHS_exp_workplace", "dr_a0500", "ph_a0500",
             "PA_MSC", "nu_a0200", "nu_c0300", "nu_c0400", "ob_a0203", "ob_b0100",
             "Subjective_body_type", "mta_clinic", "ct_a0100", "Injury_Poison"]
OVERLAP = ["ql_a0100", "mt_a0100", "Life_Satisfaction", "il_a0200", "il_b0200", "sr_a0500"]
DEPRESSION = ["mt_b0100"]
DUMMIES = [("Sleep_time", [1, 3]), ("age_10", ["40-49", "50-59", "60-69", "70+"]),
           ("income", ["2M_less", "2M-4M", "4M-6M"]), ("working", ["Y"]), ("sex", [1]),
           ("c_Elderly", [1, 2]), ("c_Fiscal", [1, 2]), ("c_Traffic", [1, 2]), ("c_Docs", [1, 2])]
CAT_LEVELS = {"Sleep_time": [1.0, 2.0, 3.0], "age_10": ["30-39", "40-49", "50-59", "60-69", "70+"],
              "income": ["2M_less", "2M-4M", "4M-6M", "6M+"], "working": ["N", "Y"], "sex": [1.0, 2.0],
              "c_Elderly": [0.0, 1.0, 2.0], "c_Fiscal": [0.0, 1.0, 2.0], "c_Traffic": [0.0, 1.0, 2.0],
              "c_Docs": [0.0, 1.0, 2.0]}
RAW_VARS = INDIV_BIN + REGIONAL_BIN + OVERLAP + list(CAT_LEVELS)        # Practical 원변수
AGE = ["age_10_40-49", "age_10_50-59", "age_10_60-69", "age_10_70+"]
SOCIO = AGE + ["income_2M_less", "income_2M-4M", "income_4M-6M", "working_Y", "sex_1"]
REGIONAL = REGIONAL_BIN + ["c_Elderly_1", "c_Elderly_2", "c_Fiscal_1", "c_Fiscal_2",
                           "c_Traffic_1", "c_Traffic_2", "c_Docs_1", "c_Docs_2"]
PRACTICAL = INDIV_BIN + ["Sleep_time_1", "Sleep_time_3"] + SOCIO + REGIONAL + OVERLAP
FULL = PRACTICAL + DEPRESSION

def load(path):
    df = pd.read_sas(path, format="sas7bdat", encoding="cp949")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan, ".": np.nan})
    return df.reset_index(drop=True)

def build_X(df, with_dep=False):
    X = pd.DataFrame(index=df.index)
    for v in INDIV_BIN + REGIONAL_BIN + OVERLAP + (DEPRESSION if with_dep else []):
        X[v] = df[v].astype(float)
    for v, levels in DUMMIES:
        for lv in levels:
            X[f"{v}_{lv}"] = ((df[v].astype(str) == lv) if isinstance(lv, str)
                              else (df[v].astype(float) == lv)).astype(float)
    assert X.isna().sum().sum() == 0, "build_X: 결측이 남아 있습니다."
    return X[(FULL if with_dep else PRACTICAL)].astype(np.float32)

def main_params(name="Practical__CatBoost"):
    """Step 4에서 2024 전체로 정한 최종 하이퍼파라미터를 불러옴"""
    with open(STEP4_MODELS + f"{name}.pkl", "rb") as fh:
        r = pickle.load(fh)
    return r["best_params"], r["model"]

def catboost(params, **extra):
    return CatBoostClassifier(**params, random_seed=SEED, thread_count=N_CORES, verbose=0,
                              allow_writing_files=False, **extra)

def logistic():
    return LogisticRegression(penalty=None, max_iter=5000)

# ======================================================================================
# 2. 빠른 가중 지표 + 군집 부트스트랩 (Step 5와 동일한 계산)
# ======================================================================================
def _ll(eta, y, w): return float(np.sum(w * (y * eta - np.logaddexp(0, eta))))

def citl_w(lp, y, w, it=50):
    a = 0.0; ll = _ll(a + lp, y, w)
    for _ in range(it):
        mu = 1 / (1 + np.exp(-np.clip(a + lp, -30, 30)))
        h = np.sum(w * mu * (1 - mu))
        if h <= 0: break
        step = np.sum(w * (y - mu)) / h
        for _ in range(30):
            ln = _ll(a + step + lp, y, w)
            if ln >= ll - 1e-10: break
            step /= 2
        a += step; ll = ln
        if abs(step) < 1e-8: break
    return a

def slope_w(lp, y, w, it=50):
    a, b = 0.0, 1.0; ll = _ll(a + b * lp, y, w)
    for _ in range(it):
        mu = 1 / (1 + np.exp(-np.clip(a + b * lp, -30, 30)))
        r = w * (y - mu); v = w * mu * (1 - mu)
        g = np.array([r.sum(), (r * lp).sum()])
        H = np.array([[v.sum(), (v * lp).sum()], [(v * lp).sum(), (v * lp * lp).sum()]])
        try: step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError: step = np.linalg.lstsq(H, g, rcond=None)[0]
        for _ in range(30):
            ln = _ll(a + step[0] + (b + step[1]) * lp, y, w)
            if ln >= ll - 1e-10: break
            step = step / 2
        a += step[0]; b += step[1]; ll = ln
        if np.abs(step).max() < 1e-8: break
    return b

def prep(p):
    _, gid = np.unique(p, return_inverse=True)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {"p": p, "gid": gid, "K": gid.max() + 1, "lp": np.log(pc / (1 - pc))}

def metrics_w(m, y, w):
    pos = np.bincount(m["gid"], weights=w * y, minlength=m["K"])
    neg = np.bincount(m["gid"], weights=w * (1 - y), minlength=m["K"])
    auc = float((pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))
    W = w.sum(); p = m["p"]
    return {"AUROC": auc, "Brier": float(np.sum(w * (p - y) ** 2) / W), "CITL": citl_w(m["lp"], y, w),
            "Slope": slope_w(m["lp"], y, w), "OE": float(np.sum(w * y) / np.sum(w * p))}

KEYS = ["AUROC", "Brier", "CITL", "Slope", "OE"]

def boot_eval(y, preds, cluster, B, seed=2025, mask=None):
    """여러 모델의 예측을 같은 시군구 부트스트랩 표본에서 평가 → 점추정·CI·SE·반복값"""
    y = np.asarray(y, float)
    _, cl = np.unique(cluster, return_inverse=True); G = cl.max() + 1
    base = np.ones_like(y) if mask is None else mask.astype(float)
    ms = {k: prep(np.asarray(p, float)) for k, p in preds.items()}
    point = {k: metrics_w(m, y, base) for k, m in ms.items()}
    rng = np.random.default_rng(seed); reps = {k: [] for k in ms}
    for _ in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[cl].astype(float) * base
        for k, m in ms.items():
            reps[k].append(metrics_w(m, y, w))
    out = {}
    for k in ms:
        R = pd.DataFrame(reps[k])
        out[k] = {"point": point[k], "reps": R,
                  "lo": R.quantile(0.025).to_dict(), "hi": R.quantile(0.975).to_dict(), "se": R.std().to_dict()}
    return out

def rows_from(res, extra=None, ref=None):
    """평가 결과 → 표 형태 (ref가 있으면 그 모델과의 쌍대 ΔAUROC CI 추가)"""
    rows = []
    for k, r in res.items():
        row = {"Model": k} | (extra.get(k, {}) if extra else {})
        for m in KEYS:
            row[m] = r["point"][m]; row[f"{m}_lo"] = r["lo"][m]; row[f"{m}_hi"] = r["hi"][m]
        if ref is not None and k != ref:
            d = res[k]["reps"]["AUROC"].to_numpy() - res[ref]["reps"]["AUROC"].to_numpy()
            row["dAUROC_vs_ref"] = res[k]["point"]["AUROC"] - res[ref]["point"]["AUROC"]
            row["dAUROC_lo"], row["dAUROC_hi"] = np.percentile(d, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)

# ======================================================================================
# 3. [A2] 결과변수 대안 정의
# ======================================================================================
def eq5d_outcomes(df):
    dims = {}
    for k, v in EQ5D_DIMS.items():
        raw = pd.to_numeric(df[v], errors="coerce")
        raw = raw.where(raw.isin([1, 2, 3]))                      # 1–3만 유효 (SAS 정의와 동일)
        dims[k] = (raw >= 2).astype(float).where(raw.notna())
    D = pd.DataFrame(dims); bad = D.isna().any(axis=1)
    out = {"Main: any of 5 dimensions": D.max(axis=1).where(~bad),
           "Alt1: >=2 dimensions": (D.sum(axis=1) >= 2).astype(float).where(~bad),
           "Alt2: any of 4 dimensions excl. anxiety/depression":
               D.drop(columns="AnxietyDepression").max(axis=1).where(~bad)}
    for k in EQ5D_DIMS:
        out[f"Dim: {k}"] = D[k]
    return out

def run_A2(d24, d25, params, params_full):
    print("\n[A2] 결과변수 대안 정의")
    for v in EQ5D_DIMS.values():
        assert v in d24.columns and v in d25.columns, f"{v}가 분석자료에 없습니다(SAS keep 목록 확인)."
    o24, o25 = eq5d_outcomes(d24), eq5d_outcomes(d25)
    agree = float((o24["Main: any of 5 dimensions"] == d24["EQ_5D_bin"]).mean())
    print(f"  재현한 Main 정의와 EQ_5D_bin 일치율(2024) = {agree:.4f}")
    X24, X25 = build_X(d24, True), build_X(d25, True)
    rows = []
    for name in o24:
        ok24, ok25 = o24[name].notna().to_numpy(), o25[name].notna().to_numpy()
        y24, y25 = o24[name][ok24].astype(int), o25[name][ok25].astype(int).to_numpy()
        preds = {}
        sets = [("Practical", PRACTICAL, params)] + ([("Full", FULL, params_full)] if name.startswith("Alt2") else [])
        for tier, cols, prm in sets:
            t0 = time.time()
            preds[f"{tier}|CatBoost"] = catboost(prm).fit(X24.loc[ok24, cols], y24).predict_proba(X25.loc[ok25, cols])[:, 1]
            preds[f"{tier}|Logistic"] = logistic().fit(X24.loc[ok24, cols], y24).predict_proba(X25.loc[ok25, cols])[:, 1]
            print(f"  {name} | {tier}: {time.time()-t0:.0f}초")
        res = boot_eval(y25, preds, d25.loc[ok25, "signgu_code"].astype(str).to_numpy(), B_BOOT)
        df = rows_from(res)
        df.insert(0, "Outcome", name)
        df.insert(2, "Prev_2024", float(y24.mean())); df.insert(3, "Prev_2025", float(y25.mean()))
        df.insert(4, "n_2025", int(ok25.sum()))
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out.attrs["agree"] = agree
    return out

# ======================================================================================
# 4. [A3] 클래스 불균형 처리
# ======================================================================================
def run_A3(d24, d25, params):
    print("\n[A3] 클래스 불균형 처리")
    X24, X25 = build_X(d24), build_X(d25)
    y24, y25 = d24["EQ_5D_bin"].astype(int), d25["EQ_5D_bin"].astype(int).to_numpy()
    prev = float(y24.mean())
    preds = {}
    preds["(1) No resampling (main)"] = catboost(params).fit(X24, y24).predict_proba(X25)[:, 1]
    Xs, ys = SMOTE(random_state=SEED).fit_resample(X24, y24)
    p_smote = catboost(params).fit(Xs, ys).predict_proba(X25)[:, 1]
    preds["(2) SMOTE"] = p_smote
    Xr = Xs.copy(); Xr[:] = np.round(Xr.to_numpy())                # 모든 변수가 0/1 → 반올림
    preds["(3) SMOTE + rounded binary values"] = catboost(params).fit(Xr, ys).predict_proba(X25)[:, 1]
    # (4) 사전확률 보정: 학습 시 유병률 0.5 → 실제 유병률 prev 로 odds 변환 (SMOTE 확률에 적용)
    odds = p_smote / (1 - p_smote) * (prev / (1 - prev))
    preds["(4) SMOTE + prior correction"] = odds / (1 + odds)
    preds["(5) Class weights (balanced)"] = catboost(params, auto_class_weights="Balanced").fit(X24, y24).predict_proba(X25)[:, 1]
    res = boot_eval(y25, preds, d25["signgu_code"].astype(str).to_numpy(), B_BOOT)
    plot_cal(y25, preds, OUT_DIR + "Fig_A3_calibration.png")
    return rows_from(res, ref="(1) No resampling (main)"), preds

def smooth_cal(p, y, df=4):
    pc = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(pc / (1 - pc))
    X = dmatrix(f"cr(x, df={df})", {"x": lp}, return_type="dataframe")
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    lo, hi = np.percentile(p, [0.5, 99.5]); g = np.linspace(lo, hi, 200)
    Xg = build_design_matrices([X.design_info], {"x": np.log(g / (1 - g))}, return_type="dataframe")[0]
    return g, fit.predict(Xg)

def plot_cal(y, preds, path):
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
    styles = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="Ideal")
    for (k, p), c, s in zip(preds.items(), cols, styles):
        g, mu = smooth_cal(p, y); ax.plot(g, mu, color=c, lw=2, ls=s, label=k)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability", ylabel="Observed proportion",
           title="Class-imbalance handling: smoothed calibration (2025)")
    ax.grid(color="#eeeeee", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

# ======================================================================================
# 5. [MI] 다중대체 (연쇄방정식, 범주형 변수용)
# ======================================================================================
def _onehot(df, cols):
    parts = []
    for c in cols:
        if c in CAT_LEVELS:
            for lv in CAT_LEVELS[c][1:]:
                parts.append((df[c] == lv).astype(np.float32).rename(f"{c}={lv}"))
        else:
            parts.append(df[c].astype(np.float32))
    return pd.concat(parts, axis=1)

def mice_categorical(df, vars_, seed):
    """연쇄방정식 다중대체 1세트. vars_ 중 결측이 있는 변수만 대체.
       - 초기값: 관측값에서 무작위 추출
       - 각 변수: 다른 모든 변수(원-핫)를 예측변수로 (다항)로지스틱 회귀 → 예측확률에서 범주 추출
       - 적합은 관측자 중 부트스트랩 표본(최대 MICE_FIT_MAX명)으로 → 모수 불확실성 반영"""
    rng = np.random.default_rng(seed)
    d = df[vars_].copy()
    miss = {v: d[v].isna().to_numpy() for v in vars_ if d[v].isna().any()}
    for v, mk in miss.items():                                         # 초기값
        obs = d.loc[~mk, v].to_numpy()
        d.loc[mk, v] = rng.choice(obs, mk.sum())
    for cyc in range(MICE_CYCLES):
        for v, mk in miss.items():
            others = [c for c in vars_ if c != v]
            Xo = _onehot(d, others).to_numpy()
            obs_idx = np.flatnonzero(~mk)
            fit_idx = rng.choice(obs_idx, min(len(obs_idx), MICE_FIT_MAX), replace=True)
            yv = d[v].to_numpy()[fit_idx]
            classes = np.unique(yv)
            if len(classes) == 1:
                d.loc[mk, v] = classes[0]; continue
            lr = LogisticRegression(max_iter=300, C=1.0).fit(Xo[fit_idx], yv.astype(str))
            pr = lr.predict_proba(Xo[mk])
            cum = pr.cumsum(axis=1); u = rng.random(len(pr))[:, None]
            draw = lr.classes_[(u > cum).sum(axis=1).clip(max=len(lr.classes_) - 1)]
            # 문자열로 적합했으므로 원래 자료형으로 되돌림
            orig = d.loc[~mk, v].iloc[0]
            d.loc[mk, v] = draw if isinstance(orig, str) else draw.astype(float)
        print(f"    MICE cycle {cyc+1}/{MICE_CYCLES} 완료", flush=True)
    return d

def rubin(qs, ses):
    qs, ses = np.asarray(qs), np.asarray(ses); M = len(qs)
    qbar = qs.mean(); W = np.mean(ses ** 2); Bv = qs.var(ddof=1) if M > 1 else 0.0
    T = W + (1 + 1 / M) * Bv; se = np.sqrt(T)
    return qbar, qbar - 1.96 * se, qbar + 1.96 * se, Bv / T if T > 0 else np.nan

def run_MI(params, main_model):
    print("\n[MI] 다중대체 민감도 분석")
    a24, a25 = load(F24_ALL), load(F25_ALL)
    imp_vars = RAW_VARS + ["EQ_5D_bin"]                     # 대체 모형에 결과변수 포함
    miss_tab = pd.DataFrame({"Variable": imp_vars,
                             "Missing_2024": [int(a24[v].isna().sum()) for v in imp_vars],
                             "Missing_2025": [int(a25[v].isna().sum()) for v in imp_vars]})
    print(f"  2024 전체 n={len(a24):,} (결측 있는 사람 {int(a24[imp_vars].isna().any(axis=1).sum()):,}), "
          f"2025 전체 n={len(a25):,} (결측 있는 사람 {int(a25[imp_vars].isna().any(axis=1).sum()):,})")
    inc25 = ~a25[imp_vars].isna().any(axis=1).to_numpy()   # 원래 분석대상(complete case)
    per_imp = []
    for m in range(M_IMP):
        t0 = time.time()
        print(f"  대체 {m+1}/{M_IMP}: 2024")
        i24 = mice_categorical(a24, imp_vars, seed=1000 + m)
        print(f"  대체 {m+1}/{M_IMP}: 2025")
        i25 = mice_categorical(a25, imp_vars, seed=2000 + m)
        # 결과가 원래 결측이던 사람은 대체 후 제외
        k24 = a24["EQ_5D_bin"].notna().to_numpy(); k25 = a25["EQ_5D_bin"].notna().to_numpy()
        X24, X25 = build_X(i24[k24].reset_index(drop=True)), build_X(i25[k25].reset_index(drop=True))
        y24 = i24.loc[k24, "EQ_5D_bin"].astype(int).to_numpy(); y25 = i25.loc[k25, "EQ_5D_bin"].astype(int).to_numpy()
        cl25 = a25.loc[k25, "signgu_code"].astype(str).to_numpy()
        p_mi = catboost(params).fit(X24, y24).predict_proba(X25)[:, 1]          # (a)
        p_cc = main_model.predict_proba(X25[PRACTICAL])[:, 1]                     # (b)
        res = boot_eval(y25, {"(a) MI-trained model, all 2025": p_mi,
                              "(b) Main model, all 2025": p_cc}, cl25, B_BOOT_MI, seed=3000 + m)
        excl = ~inc25[k25]                                                        # (c)
        res_c = boot_eval(y25, {"(c) Main model, previously excluded only": p_cc}, cl25, B_BOOT_MI,
                          seed=4000 + m, mask=excl)
        for k, r in {**res, **res_c}.items():
            row = {"Imputation": m + 1, "Analysis": k,
                   "n": int(excl.sum()) if k.startswith("(c)") else len(y25),
                   "Prevalence": float(y25[excl].mean()) if k.startswith("(c)") else float(y25.mean())}
            for kk in KEYS:
                row[kk] = r["point"][kk]; row[f"{kk}_SE"] = r["se"][kk]
            per_imp.append(row)
        print(f"  대체 {m+1} 완료: {(time.time()-t0)/60:.1f}분")
    per = pd.DataFrame(per_imp)
    pooled = []
    for k, g in per.groupby("Analysis"):
        row = {"Analysis": k, "n": int(g.n.iloc[0]), "Prevalence": g.Prevalence.mean()}
        for kk in KEYS:
            q, lo, hi, fmi = rubin(g[kk], g[f"{kk}_SE"])
            row[kk], row[f"{kk}_lo"], row[f"{kk}_hi"], row[f"{kk}_FMI"] = q, lo, hi, fmi
        pooled.append(row)
    return pd.DataFrame(pooled), per, miss_tab

# ======================================================================================
if __name__ == "__main__":
    t_all = time.time()
    d24, d25 = load(F24), load(F25)
    params, main_model = main_params("Practical__CatBoost")
    params_full, _ = main_params("Full__CatBoost")
    print(f"메인 모델 하이퍼파라미터: {params}")
    sheets = {}
    info = [("Main model hyperparameters (from Step 4)", str(params)),
            ("Bootstrap (A2, A3)", f"{B_BOOT} district-level replicates"),
            ("Multiple imputation", f"M={M_IMP}, {MICE_CYCLES} cycles, chained (multinomial) logistic models, "
                                    f"outcome included in imputation models; cases with missing outcome deleted after imputation; "
                                    f"Rubin's rules with within-imputation variance from {B_BOOT_MI} district-level bootstrap replicates")]
    if RUN_A2:
        a2 = run_A2(d24, d25, params, params_full); sheets["A2_alt_outcomes"] = a2
        info.append(("A2: agreement of reconstructed main outcome with EQ_5D_bin (2024)", f"{a2.attrs['agree']:.4f}"))
    if RUN_A3:
        a3, _ = run_A3(d24, d25, params); sheets["A3_imbalance"] = a3
    if RUN_MI:
        pooled, per, miss_tab = run_MI(params, main_model)
        sheets["MI_pooled"] = pooled; sheets["MI_by_imputation"] = per; sheets["MI_missing_counts"] = miss_tab
    with pd.ExcelWriter(OUT_DIR + "Step6_results.xlsx") as w:
        pd.DataFrame(info, columns=["Item", "Value"]).to_excel(w, sheet_name="Info", index=False)
        for k, v in sheets.items():
            v.round(5).to_excel(w, sheet_name=k, index=False)
    pd.set_option("display.width", 220)
    for k, v in sheets.items():
        cols = [c for c in ["Outcome", "Model", "Analysis", "Prev_2025", "AUROC", "AUROC_lo", "AUROC_hi",
                            "CITL", "Slope", "OE"] if c in v.columns]
        if "AUROC" not in cols: cols = list(v.columns)
        print(f"\n== {k}\n", v[cols].round(4).to_string(index=False))
    print(f"\n완료: {(time.time()-t_all)/60:.1f}분, 저장: {OUT_DIR}")
