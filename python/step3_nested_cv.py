# -*- coding: utf-8 -*-
"""
Revision Step 3. Nested grouped cross-validation: 11개 알고리즘 비교 (2024 KCHS만 사용)
==========================================================================================
리뷰어 대응
  - R1 Major 5 : 튜닝 누수·좁은 탐색범위·SMOTE → 리샘플링 없음, nested CV, 넓은 탐색범위
  - R2-1       : 2025 자료를 보기 전에 모델 확정, nested 튜닝
  - R2-2       : 로지스틱 포함 10개 이상 알고리즘을 동일한 Practical 변수로 비교
  - R1 Minor 1 : 내부검증 성능 순위를 그대로 보고

설계
  - 자료      : R_df24 (MODEL 제외기준, n=206,222). ★2025 자료는 이 단계에서 읽지 않음(봉인)★
  - 변수      : Practical tier (기존과 동일 47개 0/1 변수)
  - 바깥 CV   : StratifiedGroupKFold 5겹 (그룹 = 시군구 signgu_code) → 성능 추정
  - 안쪽 CV   : StratifiedGroupKFold 3겹 (바깥 학습셋 안에서) → 하이퍼파라미터 무작위 탐색
  - 튜닝 기준 : log loss (판별·보정을 함께 반영하는 적정 점수규칙)
  - 리샘플링  : 없음
  - 알고리즘 선택 규칙(사전 지정, 아래 SELECTION_RULE):
        바깥 5겹 평균 AUROC가 가장 높은 알고리즘.
        단, 최고 대비 AUROC 차이가 0.002 미만인 알고리즘이 여럿이면 평균 Brier가 가장 낮은 것.

사용법 (Spyder 등에서 MODE만 바꿔 실행하거나, 명령창에서 python 파일명.py probe)
  1) MODE = "probe"  : 알고리즘별 1회 학습 시간 측정 → 전체 예상 소요시간 출력 (약 10–20분)
  2) MODE = "run"    : 전체 nested CV 실행. 결과는 (알고리즘, 바깥 fold)마다 즉시 저장되므로
                       중간에 멈춰도 다시 실행하면 끝난 부분은 건너뛰고 이어서 진행
  3) MODE = "summary": 저장된 결과를 모아 엑셀 요약표 작성 (run 마지막에 자동 실행됨)

출력 (OUT_DIR)
  - fold_results/*.pkl              : 알고리즘×fold별 결과(최적 파라미터, 성능, 바깥 fold 예측확률)
  - Step3_NestedCV_summary.xlsx     : 요약(평균±SD), fold별 성능, fold별 최적 파라미터,
                                      선택된 알고리즘, 패키지 버전
  - Step3_OOF_predictions.parquet/csv : 바깥 fold 예측확률(모든 알고리즘) + 설계변수 (Step 5 가중 분석용)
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
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

# ======================================================================================
# 0. 설정
# ======================================================================================
MODE = "probe"                       # "probe" → "run" → (자동) "summary"
if len(sys.argv) > 1:
    MODE = sys.argv[1]

RAW = "path/to/KCHS_data/"
TRAIN_FILE = RAW + "r_df24.sas7bdat"           # SAS 라이브러리 DF.R_df24
OUT_DIR = "path/to/output/Step3_NestedCV/"
FOLD_DIR = OUT_DIR + "fold_results/"
os.makedirs(FOLD_DIR, exist_ok=True)

SEED = 42
N_CORES = 4                           # CPU 4코어
OUTER_K, INNER_K = 5, 3
TUNE_SCORING = "neg_log_loss"
AUROC_TIE = 0.002                     # 선택 규칙: 최고 AUROC와 이 값 미만 차이면 Brier로 결정

# 알고리즘별 무작위 탐색 횟수 (4코어 probe 결과 반영: RF·ET는 1회 학습이 가장 길고 기존 분석에서도
# 최하위였으므로 탐색 6회·트리 300–600개·깊이 ≤20으로 축소. 나머지는 유지)
N_ITER = {
    "Logistic": 1, "Lasso": 15, "ElasticNet": 15, "NaiveBayes": 15, "CART": 20,
    "RandomForest": 6, "ExtraTrees": 6, "HistGB": 20,
    "XGBoost": 15, "LightGBM": 20, "CatBoost": 10, "MLP": 10,
}
# HistGB는 LightGBM과 원리가 같아 중복되므로 제외 (11개 알고리즘)
RUN_ORDER = ["Logistic", "Lasso", "ElasticNet", "NaiveBayes", "CART",
             "LightGBM", "XGBoost", "MLP", "ExtraTrees", "RandomForest", "CatBoost"]

# ======================================================================================
# 1. 자료 및 변수 (참조범주를 명시해 더미 생성 → 기존 코드의 Practical 47개 변수와 동일)
# ======================================================================================
def load_data():
    df = pd.read_sas(TRAIN_FILE, format="sas7bdat", encoding="cp949")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df

BINARY = ["sm_a0100", "SHS_home", "SHS_exp_home", "SHS_exp_workplace", "dr_a0500", "ph_a0500",
          "PA_MSC", "nu_a0200", "nu_c0300", "nu_c0400", "ob_a0203", "ob_b0100",
          "Subjective_body_type", "mta_clinic", "ct_a0100", "Injury_Poison",
          "c_Suicide", "c_Hyper", "c_Diab", "c_Park", "c_Sports", "c_Culture"]
OVERLAP = ["ql_a0100", "mt_a0100", "Life_Satisfaction", "il_a0200", "il_b0200", "sr_a0500"]
# (변수, 더미로 만들 수준들) — 나머지 수준이 참조범주
DUMMIES = [
    ("Sleep_time", [1, 3]),                                   # 참조: 2 (5–8h)
    ("age_10", ["40-49", "50-59", "60-69", "70+"]),           # 참조: 30-39
    ("income", ["2M_less", "2M-4M", "4M-6M"]),                # 참조: 6M+
    ("working", ["Y"]),                                       # 참조: N
    ("sex", [1]),                                             # 참조: 2 (여성)
    ("c_Elderly", [1, 2]), ("c_Fiscal", [1, 2]), ("c_Traffic", [1, 2]), ("c_Docs", [1, 2]),
]

def build_X(df):
    X = pd.DataFrame(index=df.index)
    for v in BINARY + OVERLAP:
        X[v] = df[v].astype(float)
    for v, levels in DUMMIES:
        for lv in levels:
            if isinstance(lv, str):
                X[f"{v}_{lv}"] = (df[v].astype(str) == lv).astype(float)
            else:
                X[f"{v}_{lv}"] = (df[v].astype(float) == lv).astype(float)
    assert X.isna().sum().sum() == 0, "결측이 있습니다. R_df24가 분석대상(excluded=0)만 담고 있는지 확인하세요."
    bad = [c for c in X.columns if not set(np.unique(X[c])) <= {0.0, 1.0}]
    assert not bad, f"0/1이 아닌 변수: {bad}"
    for v, levels in DUMMIES:           # 각 더미가 실제로 1을 갖는지(수준 표기 불일치 방지)
        for lv in levels:
            assert X[f"{v}_{lv}"].sum() > 0, f"{v}={lv} 인 사람이 0명입니다. 수준 표기를 확인하세요."
    return X.astype(np.float32)

# ======================================================================================
# 2. 알고리즘과 탐색범위 (기존 상한 0.05/600/8에 걸렸다는 지적 → 범위를 넓힘)
# ======================================================================================
def lr_none():
    return None if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 2) else "none"

def get_spaces():
    T = N_CORES
    return {
        "Logistic": (LogisticRegression(penalty=lr_none(), max_iter=5000), {}, T),
        "Lasso": (LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000),
                  {"C": loguniform(1e-4, 1e2)}, T),
        "ElasticNet": (LogisticRegression(penalty="elasticnet", solver="saga", max_iter=3000, tol=1e-3),
                       {"C": loguniform(1e-4, 1e2), "l1_ratio": uniform(0, 1)}, T),
        "NaiveBayes": (BernoulliNB(), {"alpha": loguniform(1e-3, 1e2)}, T),
        "CART": (DecisionTreeClassifier(random_state=SEED),
                 {"max_depth": randint(3, 21), "min_samples_leaf": loguniform(10, 3000),
                  "criterion": ["gini", "entropy"]}, T),
        "RandomForest": (RandomForestClassifier(random_state=SEED, n_jobs=T),
                         {"n_estimators": randint(300, 601), "max_depth": [6, 10, 15, 20],
                          "max_features": ["sqrt", 0.3, 0.5], "min_samples_leaf": loguniform(5, 300)}, 1),
        "ExtraTrees": (ExtraTreesClassifier(random_state=SEED, n_jobs=T),
                       {"n_estimators": randint(300, 601), "max_depth": [6, 10, 15, 20],
                        "max_features": ["sqrt", 0.3, 0.5], "min_samples_leaf": loguniform(5, 300)}, 1),
        "HistGB": (HistGradientBoostingClassifier(random_state=SEED, early_stopping=True,
                                                  validation_fraction=0.1, n_iter_no_change=30, max_iter=2000),
                   {"learning_rate": loguniform(0.01, 0.3), "max_leaf_nodes": randint(8, 256),
                    "min_samples_leaf": loguniform(20, 2000), "l2_regularization": loguniform(1e-3, 10)}, 1),
        "XGBoost": (XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=T, eval_metric="logloss"),
                    {"n_estimators": randint(200, 2001), "learning_rate": loguniform(0.01, 0.3),
                     "max_depth": randint(2, 13), "min_child_weight": loguniform(1, 100),
                     "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.5, 0.5),
                     "reg_lambda": loguniform(0.1, 30)}, 1),
        "LightGBM": (LGBMClassifier(random_state=SEED, n_jobs=T, verbose=-1, subsample_freq=1),
                     {"n_estimators": randint(200, 2001), "learning_rate": loguniform(0.01, 0.3),
                      "num_leaves": randint(8, 257), "max_depth": [-1, 4, 6, 8, 10, 12],
                      "min_child_samples": loguniform(10, 1000), "subsample": uniform(0.5, 0.5),
                      "colsample_bytree": uniform(0.5, 0.5), "reg_lambda": loguniform(1e-3, 30)}, 1),
        "CatBoost": (CatBoostClassifier(random_seed=SEED, thread_count=T, verbose=0, allow_writing_files=False),
                     {"iterations": randint(300, 1501), "learning_rate": loguniform(0.01, 0.3),
                      "depth": randint(4, 9), "l2_leaf_reg": loguniform(1, 30)}, 1),
        "MLP": (MLPClassifier(random_state=SEED, early_stopping=True, max_iter=200, batch_size=512),
                {"hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)], "alpha": loguniform(1e-5, 1e-1),
                 "learning_rate_init": loguniform(1e-4, 1e-2)}, 2),
    }
# 세 번째 값 = RandomizedSearchCV의 n_jobs (자체 멀티스레드 모델은 1, 단일스레드 모델은 4)

# ======================================================================================
# 3. 성능 지표
# ======================================================================================
def calib(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    if np.std(lp) < 1e-8:                       # 예측이 모두 같으면 기울기 정의 불가
        slope = np.nan
    else:
        slope = sm.GLM(y, sm.add_constant(lp, has_constant="add"), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return citl, slope

def metrics(y, p):
    citl, slope = calib(y, p)
    return {"AUROC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p),
            "LogLoss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            "CITL": citl, "Slope": slope, "Mean_pred": float(np.mean(p)), "Observed": float(np.mean(y))}

def outer_splits(X, y, g):
    return list(StratifiedGroupKFold(n_splits=OUTER_K, shuffle=True, random_state=SEED).split(X, y, g))

class IntWrap:
    """loguniform 정수 파라미터 → 정수로 반올림해 주는 분포 래퍼"""
    def __init__(self, dist): self.dist = dist
    def rvs(self, *a, **k):
        v = self.dist.rvs(*a, **k)
        return np.round(v).astype(int) if np.ndim(v) else int(round(v))

def wrap_int_params(space):
    out = {}
    for k, v in space.items():
        out[k] = IntWrap(v) if k in ("min_samples_leaf", "min_child_samples") and hasattr(v, "rvs") else v
    return out

# ======================================================================================
# 4. 실행
# ======================================================================================
def fit_one(name, X, y, g, tr_idx, te_idx, k):
    est, space, search_jobs = get_spaces()[name]
    space = wrap_int_params(space)
    Xtr, ytr, gtr = X.iloc[tr_idx], y.iloc[tr_idx], g.iloc[tr_idx]
    t0 = time.time()
    if N_ITER[name] <= 1 or not space:
        model = est.fit(Xtr, ytr); best, inner = {}, np.nan
    else:
        inner_cv = StratifiedGroupKFold(n_splits=INNER_K, shuffle=True, random_state=SEED + k)
        rs = RandomizedSearchCV(est, space, n_iter=N_ITER[name], scoring=TUNE_SCORING, cv=inner_cv,
                                refit=True, random_state=SEED + k, n_jobs=search_jobs, error_score=np.nan)
        rs.fit(Xtr, ytr, groups=gtr)
        model, best, inner = rs.best_estimator_, rs.best_params_, rs.best_score_
    p = model.predict_proba(X.iloc[te_idx])[:, 1]
    res = {"Model": name, "Fold": k, "best_params": {kk: (vv.item() if hasattr(vv, "item") else vv)
                                                      for kk, vv in best.items()},
           "inner_logloss": -inner if inner == inner else np.nan,
           "minutes": (time.time() - t0) / 60, "te_idx": te_idx, "pred": p.astype(np.float32)}
    res.update(metrics(y.iloc[te_idx].values, p))
    return res

def probe(X, y, g):
    """바깥 1번 fold 학습셋에서 중간값 파라미터로 1회 학습 → 예상 소요시간"""
    tr_idx, te_idx = outer_splits(X, y, g)[0]
    inner_tr = np.random.RandomState(SEED).choice(tr_idx, int(len(tr_idx) * 2 / 3), replace=False)
    rows = []
    for name in RUN_ORDER:
        est, space, _ = get_spaces()[name]
        params = {k: (v[len(v) // 2] if isinstance(v, list) else v.rvs(random_state=SEED))
                  for k, v in wrap_int_params(space).items()}
        est.set_params(**params)
        t0 = time.time(); est.fit(X.iloc[inner_tr], y.iloc[inner_tr]); t = time.time() - t0
        fits = 1 if N_ITER[name] <= 1 else N_ITER[name] * INNER_K + 1
        _, _, sj = get_spaces()[name]
        est_min = t * fits * OUTER_K / 60 / (min(sj, INNER_K * N_ITER[name]) if sj > 1 else 1)
        rows.append({"Model": name, "sec_per_fit": round(t, 1), "n_fits_per_fold": fits,
                     "est_total_minutes": round(est_min, 1)})
        print(rows[-1])
    out = pd.DataFrame(rows)
    print(out); print(f"\n예상 총 소요시간: 약 {out.est_total_minutes.sum() / 60:.1f}시간 "
                      f"(탐색 파라미터에 따라 0.5–2배 변동)")
    out.to_csv(OUT_DIR + "Step3_probe_timing.csv", index=False)

def run(X, y, g):
    splits = outer_splits(X, y, g)
    for name in RUN_ORDER:
        for k, (tr_idx, te_idx) in enumerate(splits, 1):
            f = f"{FOLD_DIR}{name}_fold{k}.pkl"
            if os.path.exists(f):
                continue
            print(f"[{time.strftime('%H:%M:%S')}] {name} fold {k}/{OUTER_K} ...", flush=True)
            res = fit_one(name, X, y, g, tr_idx, te_idx, k)
            with open(f, "wb") as fh:
                pickle.dump(res, fh)
            print(f"    AUROC {res['AUROC']:.4f}  Brier {res['Brier']:.4f}  "
                  f"{res['minutes']:.1f}분  best={res['best_params']}", flush=True)

def summarize(df, X, y):
    rs = []
    for f in sorted(os.listdir(FOLD_DIR)):
        if f.endswith(".pkl"):
            with open(FOLD_DIR + f, "rb") as fh:
                rs.append(pickle.load(fh))
    if not rs:
        print("저장된 결과가 없습니다."); return
    per = pd.DataFrame([{k: v for k, v in r.items() if k not in ("te_idx", "pred", "best_params")} for r in rs])
    per = per.sort_values(["Model", "Fold"])
    params = pd.DataFrame([{"Model": r["Model"], "Fold": r["Fold"], "best_params": json.dumps(r["best_params"])}
                           for r in rs]).sort_values(["Model", "Fold"])
    complete = per.groupby("Model").Fold.count()
    complete = complete[complete == OUTER_K].index

    # 바깥 fold 예측을 모은 OOF 예측 → pooled 지표
    oof = pd.DataFrame({"row": np.arange(len(y)), "y": y.values})
    for c in ("signgu_code", "kstrata", "SPOT_NO", "wt_p"):
        oof[c] = df[c].values
    oof["outer_fold"] = 0
    for r in rs:
        if r["Model"] in complete:
            oof.loc[r["te_idx"], f"p_{r['Model']}"] = r["pred"]
            oof.loc[r["te_idx"], "outer_fold"] = r["Fold"]

    summ = []
    for m in complete:
        d = per[per.Model == m]
        row = {"Model": m}
        for met in ("AUROC", "Brier", "LogLoss", "CITL", "Slope"):
            row[f"{met}_mean"] = d[met].mean(); row[f"{met}_SD"] = d[met].std()
        pooled = metrics(oof.y.values, oof[f"p_{m}"].values)
        row.update({f"Pooled_{k}": v for k, v in pooled.items() if k in ("AUROC", "Brier", "CITL", "Slope")})
        row["Minutes_total"] = d.minutes.sum()
        summ.append(row)
    summ = pd.DataFrame(summ).sort_values("AUROC_mean", ascending=False)
    # 사전 지정 선택 규칙
    top = summ.AUROC_mean.max()
    cand = summ[summ.AUROC_mean > top - AUROC_TIE].sort_values("Brier_mean")
    chosen = cand.iloc[0].Model
    rule = pd.DataFrame({
        "Item": ["Selection rule", "Candidates within tie margin", "Selected algorithm", "Models completed"],
        "Value": [f"Highest mean outer-fold AUROC; if multiple within {AUROC_TIE}, lowest mean Brier",
                  ", ".join(cand.Model), chosen, f"{len(complete)} / {len(RUN_ORDER)}"]})
    vers = pd.DataFrame({"Package": ["python", "sklearn", "xgboost", "lightgbm", "catboost", "statsmodels"],
                         "Version": [platform.python_version(), sklearn.__version__,
                                     __import__("xgboost").__version__, __import__("lightgbm").__version__,
                                     __import__("catboost").__version__, sm.__version__]})
    with pd.ExcelWriter(OUT_DIR + "Step3_NestedCV_summary.xlsx") as w:
        summ.round(4).to_excel(w, sheet_name="Summary", index=False)
        rule.to_excel(w, sheet_name="Selection", index=False)
        per.round(4).to_excel(w, sheet_name="Per_fold", index=False)
        params.to_excel(w, sheet_name="Best_params", index=False)
        vers.to_excel(w, sheet_name="Versions", index=False)
    try:
        oof.to_parquet(OUT_DIR + "Step3_OOF_predictions.parquet", index=False)
    except Exception:
        oof.to_csv(OUT_DIR + "Step3_OOF_predictions.csv", index=False)
    print(summ[["Model", "AUROC_mean", "AUROC_SD", "Brier_mean", "CITL_mean", "Slope_mean"]].round(4).to_string(index=False))
    print(f"\n선택된 알고리즘: {chosen}  (후보: {', '.join(cand.Model)})")

# ======================================================================================
if __name__ == "__main__":
    df = load_data()
    X = build_X(df)
    y = df["EQ_5D_bin"].astype(int).reset_index(drop=True)
    g = df["signgu_code"].astype(str).reset_index(drop=True)
    X = X.reset_index(drop=True); df = df.reset_index(drop=True)
    print(f"n={len(y):,}, 유병률={y.mean():.4f}, 변수 {X.shape[1]}개, 시군구 {g.nunique()}개")
    if MODE == "probe":
        probe(X, y, g)
    elif MODE == "run":
        run(X, y, g); summarize(df, X, y)
    elif MODE == "summary":
        summarize(df, X, y)
