# -*- coding: utf-8 -*-
"""
Revision Step 4. 최종 모델 학습(2024 전체) → 2025 예측확률 저장
==========================================================================================
목적
  Step 3(nested CV)에서 사전 규칙으로 CatBoost가 메인 알고리즘으로 선택됨.
  이제 2024 전체 자료로 최종 모델을 만들고, 이 단계에서 처음으로 2025 자료를 열어
  예측확률을 저장한다. 성능의 본격적인 평가(CI, 가중, DCA 등)는 Step 5에서 한다.

학습하는 모델 (모두 리샘플링 없음, 2024 전체 자료로 학습)
  [A] 알고리즘 비교 (R2-2: 10개 이상 알고리즘의 2025 성능)
      - Practical 변수 × 11개 알고리즘 (Step 3과 같은 탐색범위·횟수로 2024 전체에서 다시 튜닝)
  [B] 예측변수 겹침(construct overlap) 분석 (R1-3, 기존 A1) + 개인변수만 모델 (R2-5)
      - 아래 FEATURE_SETS 각각에 대해 CatBoost(개별 튜닝) + 로지스틱(튜닝 없음)
        Full / Practical / Practical−SRH / Practical−SRH−Life satisfaction /
        Restricted / Restricted−counselling−health centre / Individual-only(지역지표 제외)
      - 세 tier의 최적값이 같았던 문제(R1-5) → tier마다 따로 튜닝
  [C] 단순 비교기준 (R1-2): 로지스틱 회귀
      - SRH 단독 / 연령 단독 / SRH+연령+성별

튜닝 절차 (Step 3 안쪽 루프와 동일)
  - 2024 전체에서 StratifiedGroupKFold 3겹(그룹 = 시군구), 무작위 탐색, 기준 = log loss
  - 최적 조합으로 2024 전체에 다시 학습(refit)

예상 소요시간 (4코어): 약 3–4시간
  - CatBoost 튜닝 7회(변수조합별) ≈ 2.5시간, Practical의 나머지 알고리즘 ≈ 1시간, 로지스틱 수 분
  - (변수조합, 알고리즘)마다 결과를 즉시 저장 → 중간에 멈춰도 다시 실행하면 이어서 진행

출력 (OUT_DIR)
  - models/*.pkl                       : 최종 모델·최적 파라미터·2025 예측확률
  - Step4_predictions_2025.csv         : 2025 예측확률(모든 모델) + 결과 + 설계변수 + 하위집단 변수 (Step 5 입력)
  - Step4_summary.xlsx                 : 최종 하이퍼파라미터, 2025 간이 성능(비가중·점추정), 변수 목록, 버전
  - Step4_log.txt                      : 2025 자료를 처음 연 시각 등 기록(투명성)

실행: 명령 프롬프트에서  python Revision_Step4_FinalModels.py run
      (Spyder에서는 아래 MODE = "run" 확인 후 F5)
"""
import os, sys, time, json, pickle, platform, warnings
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
import statsmodels.api as sm
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

# ======================================================================================
# 0. 설정
# ======================================================================================
MODE = "run"                          # "run" 또는 "summary"(저장된 결과로 요약표만 다시 작성)
if len(sys.argv) > 1:
    MODE = sys.argv[1]

RAW = "path/to/KCHS_data/"
TRAIN_FILE = RAW + "r_df24.sas7bdat"           # DF.R_df24 (분석대상만, n=206,222)
TEST_FILE = RAW + "r_df25.sas7bdat"            # DF.R_df25 (분석대상만, n=208,743)
OUT_DIR = "path/to/output/Step4_FinalModels/"
MODEL_DIR = OUT_DIR + "models/"
os.makedirs(MODEL_DIR, exist_ok=True)

SEED = 42
N_CORES = 4
TUNE_K = 3                            # Step 3 안쪽 루프와 동일
TUNE_SCORING = "neg_log_loss"
MAIN_ALG = "CatBoost"                 # Step 3에서 사전 규칙으로 선택됨

# 알고리즘별 무작위 탐색 횟수 (Step 3과 동일; HistGB 제외)
N_ITER = {"Logistic": 1, "Lasso": 15, "ElasticNet": 15, "NaiveBayes": 15, "CART": 20,
          "RandomForest": 6, "ExtraTrees": 6, "XGBoost": 15, "LightGBM": 20, "CatBoost": 10, "MLP": 10}
ALL_ALGS = ["Logistic", "Lasso", "ElasticNet", "NaiveBayes", "CART",
            "LightGBM", "XGBoost", "MLP", "ExtraTrees", "RandomForest", "CatBoost"]

# Step 5(하위집단·가중 분석)에서 쓸 변수 — 예측확률 파일에 함께 저장
KEEP_VARS = ["signgu_code", "kstrata", "SPOT_NO", "wt_p", "age_10", "sex", "income",
             "dong_ty_code", "house_ty_code"]   # 동/읍·면, 주택유형 (R1 Minor 10: 공정성 하위집단)

# ======================================================================================
# 1. 자료 및 변수 (Step 3과 동일한 더미 규칙 + 우울증상 mt_b0100 추가)
# ======================================================================================
REGIONAL_BIN = ["c_Suicide", "c_Hyper", "c_Diab", "c_Park", "c_Sports", "c_Culture"]
INDIV_BIN = ["sm_a0100", "SHS_home", "SHS_exp_home", "SHS_exp_workplace", "dr_a0500", "ph_a0500",
             "PA_MSC", "nu_a0200", "nu_c0300", "nu_c0400", "ob_a0203", "ob_b0100",
             "Subjective_body_type", "mta_clinic", "ct_a0100", "Injury_Poison"]
OVERLAP = ["ql_a0100", "mt_a0100", "Life_Satisfaction", "il_a0200", "il_b0200", "sr_a0500"]
DEPRESSION = ["mt_b0100"]
DUMMIES = [                                                    # (변수, 더미 수준) — 나머지가 참조범주
    ("Sleep_time", [1, 3]),                                    # 참조: 2 (5–8h)
    ("age_10", ["40-49", "50-59", "60-69", "70+"]),            # 참조: 30-39
    ("income", ["2M_less", "2M-4M", "4M-6M"]),                 # 참조: 6M+
    ("working", ["Y"]),                                        # 참조: N
    ("sex", [1]),                                              # 참조: 2 (여성)
    ("c_Elderly", [1, 2]), ("c_Fiscal", [1, 2]), ("c_Traffic", [1, 2]), ("c_Docs", [1, 2]),
]

def load(path):
    df = pd.read_sas(path, format="sas7bdat", encoding="cp949")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df.reset_index(drop=True)

def build_X(df):
    X = pd.DataFrame(index=df.index)
    for v in INDIV_BIN + REGIONAL_BIN + OVERLAP + DEPRESSION:
        X[v] = df[v].astype(float)
    for v, levels in DUMMIES:
        for lv in levels:
            X[f"{v}_{lv}"] = ((df[v].astype(str) == lv) if isinstance(lv, str)
                              else (df[v].astype(float) == lv)).astype(float)
    assert X.isna().sum().sum() == 0, "결측이 있습니다. 분석대상만 담긴 자료인지 확인하세요."
    for v, levels in DUMMIES:
        for lv in levels:
            assert X[f"{v}_{lv}"].sum() > 0, f"{v}={lv} 인 사람이 0명입니다. 수준 표기를 확인하세요."
    return X.astype(np.float32)

# --- 변수 묶음 ---
AGE = ["age_10_40-49", "age_10_50-59", "age_10_60-69", "age_10_70+"]
SOCIO = AGE + ["income_2M_less", "income_2M-4M", "income_4M-6M", "working_Y", "sex_1"]
SLEEP = ["Sleep_time_1", "Sleep_time_3"]
REGIONAL = REGIONAL_BIN + ["c_Elderly_1", "c_Elderly_2", "c_Fiscal_1", "c_Fiscal_2",
                           "c_Traffic_1", "c_Traffic_2", "c_Docs_1", "c_Docs_2"]
BASE = INDIV_BIN + SLEEP + SOCIO + REGIONAL                    # = 기존 Restricted (41개)
PRACTICAL = BASE + OVERLAP                                     # 47개
FULL = PRACTICAL + DEPRESSION                                  # 48개

def drop(cols, rm):
    return [c for c in cols if c not in rm]

# 겹침 분석용 변수조합 [B]: CatBoost(개별 튜닝) + 로지스틱
FEATURE_SETS = {
    "Full": FULL,
    "Practical": PRACTICAL,                                              # 메인
    "Practical_minus_SRH": drop(PRACTICAL, ["ql_a0100"]),
    "Practical_minus_SRH_LS": drop(PRACTICAL, ["ql_a0100", "Life_Satisfaction"]),
    "Restricted": BASE,
    "Restricted_minus_MHC_HC": drop(BASE, ["mta_clinic", "ct_a0100"]),  # R1-3: 상담·보건소 이용도 제외
    "Individual_only": drop(PRACTICAL, REGIONAL),                        # R2-5: 지역지표 제외
}
# 단순 비교기준 [C]: 로지스틱만
BENCHMARKS = {
    "Bench_SRH": ["ql_a0100"],
    "Bench_Age": AGE,
    "Bench_SRH_Age_Sex": ["ql_a0100"] + AGE + ["sex_1"],
}

def job_list():
    """(변수조합, 알고리즘) 실행 목록. 빠른 것부터 → 오래 걸리는 CatBoost는 마지막."""
    jobs = [(fs, "Logistic") for fs in list(BENCHMARKS) + list(FEATURE_SETS)]
    jobs += [("Practical", a) for a in ALL_ALGS if a not in ("Logistic", "CatBoost")]
    jobs += [(fs, "CatBoost") for fs in FEATURE_SETS]
    return jobs

def cols_of(fs):
    return BENCHMARKS.get(fs) or FEATURE_SETS[fs]

# ======================================================================================
# 2. 알고리즘과 탐색범위 (Step 3과 동일)
# ======================================================================================
class IntWrap:
    """log-uniform으로 뽑은 값을 정수로 반올림하는 분포 래퍼 (min_samples_leaf 등)"""
    def __init__(self, dist): self.dist = dist
    def rvs(self, *a, **k):
        v = self.dist.rvs(*a, **k)
        return np.round(v).astype(int) if np.ndim(v) else int(round(v))

def get_space(name):
    T = N_CORES
    lr_none = None if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 2) else "none"
    S = {
        "Logistic": (LogisticRegression(penalty=lr_none, max_iter=5000), {}, T),
        "Lasso": (LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000),
                  {"C": loguniform(1e-4, 1e2)}, T),
        "ElasticNet": (LogisticRegression(penalty="elasticnet", solver="saga", max_iter=3000, tol=1e-3),
                       {"C": loguniform(1e-4, 1e2), "l1_ratio": uniform(0, 1)}, T),
        "NaiveBayes": (BernoulliNB(), {"alpha": loguniform(1e-3, 1e2)}, T),
        "CART": (DecisionTreeClassifier(random_state=SEED),
                 {"max_depth": randint(3, 21), "min_samples_leaf": IntWrap(loguniform(10, 3000)),
                  "criterion": ["gini", "entropy"]}, T),
        "RandomForest": (RandomForestClassifier(random_state=SEED, n_jobs=T),
                         {"n_estimators": randint(300, 601), "max_depth": [6, 10, 15, 20],
                          "max_features": ["sqrt", 0.3, 0.5], "min_samples_leaf": IntWrap(loguniform(5, 300))}, 1),
        "ExtraTrees": (ExtraTreesClassifier(random_state=SEED, n_jobs=T),
                       {"n_estimators": randint(300, 601), "max_depth": [6, 10, 15, 20],
                        "max_features": ["sqrt", 0.3, 0.5], "min_samples_leaf": IntWrap(loguniform(5, 300))}, 1),
        "XGBoost": (XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=T, eval_metric="logloss"),
                    {"n_estimators": randint(200, 2001), "learning_rate": loguniform(0.01, 0.3),
                     "max_depth": randint(2, 13), "min_child_weight": loguniform(1, 100),
                     "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.5, 0.5),
                     "reg_lambda": loguniform(0.1, 30)}, 1),
        "LightGBM": (LGBMClassifier(random_state=SEED, n_jobs=T, verbose=-1, subsample_freq=1),
                     {"n_estimators": randint(200, 2001), "learning_rate": loguniform(0.01, 0.3),
                      "num_leaves": randint(8, 257), "max_depth": [-1, 4, 6, 8, 10, 12],
                      "min_child_samples": IntWrap(loguniform(10, 1000)), "subsample": uniform(0.5, 0.5),
                      "colsample_bytree": uniform(0.5, 0.5), "reg_lambda": loguniform(1e-3, 30)}, 1),
        "CatBoost": (CatBoostClassifier(random_seed=SEED, thread_count=T, verbose=0, allow_writing_files=False),
                     {"iterations": randint(300, 1501), "learning_rate": loguniform(0.01, 0.3),
                      "depth": randint(4, 9), "l2_leaf_reg": loguniform(1, 30)}, 1),
        "MLP": (MLPClassifier(random_state=SEED, early_stopping=True, max_iter=200, batch_size=512),
                {"hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)], "alpha": loguniform(1e-5, 1e-1),
                 "learning_rate_init": loguniform(1e-4, 1e-2)}, 2),
    }
    return S[name]       # (추정기, 탐색범위, RandomizedSearchCV의 n_jobs)

# ======================================================================================
# 3. 간이 성능 지표 (비가중 점추정; CI·가중·DCA는 Step 5)
# ======================================================================================
def calib(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    slope = np.nan if np.std(lp) < 1e-8 else \
        sm.GLM(y, sm.add_constant(lp, has_constant="add"), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return citl, slope

def quick_metrics(y, p):
    citl, slope = calib(y, p)
    return {"AUROC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p),
            "LogLoss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "CITL": citl, "Slope": slope,
            "O/E": float(np.mean(y) / np.mean(p))}

# ======================================================================================
# 4. 학습
# ======================================================================================
def fname(fs, alg):
    return f"{MODEL_DIR}{fs}__{alg}.pkl"

def fit_job(fs, alg, X24, y24, g24, X25, y25):
    cols = cols_of(fs)
    est, space, search_jobs = get_space(alg)
    t0 = time.time()
    if N_ITER[alg] <= 1 or not space:                    # 로지스틱(튜닝 없음)
        model = est.fit(X24[cols], y24); best, inner = {}, np.nan
    else:
        cv = StratifiedGroupKFold(n_splits=TUNE_K, shuffle=True, random_state=SEED)
        rs = RandomizedSearchCV(est, space, n_iter=N_ITER[alg], scoring=TUNE_SCORING, cv=cv, refit=True,
                                random_state=SEED, n_jobs=search_jobs, error_score=np.nan)
        rs.fit(X24[cols], y24, groups=g24)               # 2024 전체에서 튜닝 → 최적값으로 2024 전체 재학습
        model, best, inner = rs.best_estimator_, rs.best_params_, -rs.best_score_
    p25 = model.predict_proba(X25[cols])[:, 1].astype(np.float32)
    res = {"FeatureSet": fs, "Algorithm": alg, "n_features": len(cols), "features": cols,
           "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()},
           "inner_cv_logloss": inner, "minutes": (time.time() - t0) / 60,
           "model": model, "pred_2025": p25}
    res.update(quick_metrics(y25.values, p25))
    return res

def run(df24, df25, X24, y24, g24, X25, y25):
    with open(OUT_DIR + "Step4_log.txt", "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 2025 data loaded for prediction "
                f"(main algorithm '{MAIN_ALG}' fixed in Step 3 before this point). "
                f"n2024={len(y24):,}, n2025={len(y25):,}\n")
    for fs, alg in job_list():
        f = fname(fs, alg)
        if os.path.exists(f):
            continue
        print(f"[{time.strftime('%H:%M:%S')}] {fs} × {alg} ({len(cols_of(fs))} vars) ...", flush=True)
        res = fit_job(fs, alg, X24, y24, g24, X25, y25)
        with open(f, "wb") as fh:
            pickle.dump(res, fh)
        print(f"    2025 AUROC {res['AUROC']:.4f}  Brier {res['Brier']:.4f}  slope {res['Slope']:.3f}  "
              f"{res['minutes']:.1f}분  best={res['best_params']}", flush=True)

def summarize(df25, y25):
    rows, pred = [], pd.DataFrame({"y": y25.values})
    lower = {c.lower(): c for c in df25.columns}
    for c in KEEP_VARS:
        src = c if c in df25.columns else lower.get(c.lower())     # 대소문자 차이 허용 (예: DONG_TY_CODE)
        assert src is not None, f"2025 자료에 {c} 변수가 없습니다."
        pred[c] = df25[src].values
    for fs, alg in job_list():
        f = fname(fs, alg)
        if not os.path.exists(f):
            continue
        with open(f, "rb") as fh:
            r = pickle.load(fh)
        pred[f"p__{fs}__{alg}"] = r["pred_2025"]
        rows.append({k: v for k, v in r.items() if k not in ("model", "pred_2025", "features")}
                    | {"best_params": json.dumps(r["best_params"])})
    if not rows:
        print("저장된 결과가 없습니다."); return
    res = pd.DataFrame(rows)
    order = {fs: i for i, fs in enumerate(list(BENCHMARKS) + list(FEATURE_SETS))}
    res["_o"] = res.FeatureSet.map(order); res = res.sort_values(["_o", "Algorithm"]).drop(columns="_o")
    feats = pd.DataFrame([{"FeatureSet": fs, "n_features": len(c), "features": ", ".join(c)}
                          for fs, c in {**BENCHMARKS, **FEATURE_SETS}.items()])
    vers = pd.DataFrame({"Package": ["python", "sklearn", "xgboost", "lightgbm", "catboost", "statsmodels"],
                         "Version": [platform.python_version(), sklearn.__version__,
                                     __import__("xgboost").__version__, __import__("lightgbm").__version__,
                                     __import__("catboost").__version__, sm.__version__]})
    with pd.ExcelWriter(OUT_DIR + "Step4_summary.xlsx") as w:
        res.round(4).to_excel(w, sheet_name="Final_models_2025_quick", index=False)
        feats.to_excel(w, sheet_name="Feature_sets", index=False)
        vers.to_excel(w, sheet_name="Versions", index=False)
    pred.to_csv(OUT_DIR + "Step4_predictions_2025.csv", index=False, encoding="utf-8-sig")
    show = res[["FeatureSet", "Algorithm", "n_features", "AUROC", "Brier", "CITL", "Slope", "O/E"]]
    print(show.round(4).to_string(index=False))
    print(f"\n완료: {len(res)}개 모델 / 계획 {len(job_list())}개")

# ======================================================================================
if __name__ == "__main__":
    df24, df25 = load(TRAIN_FILE), load(TEST_FILE)
    X24, X25 = build_X(df24), build_X(df25)
    y24, y25 = df24["EQ_5D_bin"].astype(int), df25["EQ_5D_bin"].astype(int)
    g24 = df24["signgu_code"].astype(str)
    print(f"2024 n={len(y24):,} (유병률 {y24.mean():.4f}) | 2025 n={len(y25):,} (유병률 {y25.mean():.4f}) | "
          f"시군구 {g24.nunique()}개 | 계획된 모델 {len(job_list())}개")
    if MODE == "run":
        run(df24, df25, X24, y24, g24, X25, y25)
    summarize(df25, y25)
