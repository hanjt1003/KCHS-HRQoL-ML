# -*- coding: utf-8 -*-
"""
Revision Step 7. 해석 가능성 분석 (메인 모델: Practical × CatBoost, Step 4 최종 모델)
==========================================================================================
리뷰어 대응
  R1 Minor 3 : 묶음(grouped) SHAP 오류
               - "지역 인프라 ~10%"는 실제로는 지역지표 전체의 합이었고, 공원·체육·문화는 약 2.4%
               - 연령·소득은 묶지 않아 여러 더미로 쪼개져 과소평가됨
               - '교통안전(묶음)'이 단일 더미보다 작게 나오는 현상 설명 필요
               → (1) 원변수 단위 묶음(더미를 원래 변수로 합침), (2) 영역(domain) 단위 묶음을
                  같은 규칙(개인별로 SHAP을 먼저 합한 뒤 절댓값의 평균)으로 계산하고,
                  영역 정의(특히 지역지표를 보건결과 / 인프라 / 사회경제로 나눔)를 명시
  R1-7       : Anchor 해석 오류
               - Anchor precision(모델 예측과의 일치율)을 PPV(실제 결과 기준)로 잘못 해석
               - 0.949처럼 목표 0.95에 못 미친 규칙을 그대로 제시
               - 관측 유병률·민감도·적용범위(coverage)를 함께 보고하라
               → 각 규칙을 2025 자료 전체에 적용해 경험적으로 평가:
                  적용범위(해당자 수·비율), 모델 예측 일치율(= 경험적 precision),
                  해당자 중 실제 Impaired 비율(관측 유병률), 전체 Impaired 중 포착 비율(민감도)
                  + 목표 precision(0.95) 달성 여부 표시
  R1-2 보완  : 투명한 비교모델로 Practical 로지스틱 회귀의 오즈비(95% CI, 시군구 군집-강건 SE)

분석 자료
  - SHAP: 2025 검증자료 전체 (n = 208,743), CatBoost 내장 TreeSHAP(정확한 값, 빠름)
  - 로지스틱 OR: 2024 개발자료 (메인 모델과 같은 자료)
  - Anchor / LIME: 2025 검증자료에서 위험군별(고위험 상위 5%, 저위험 하위 5%, 경계 0.45–0.55)
                   무작위 5명씩 (극단값 1등만 고르던 기존 방식 대신 무작위 추출로 대표성 확보)

예상 소요시간 (4코어): SHAP 2–5분, 로지스틱 1분, Anchor 10–20분, LIME 2분
필요 패키지: catboost, shap(그림용), anchor-exp, lime, statsmodels
출력: Step7_Interpretability/Step7_results.xlsx, Fig_SHAP_*.png
"""
import os, sys, time, pickle, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from catboost import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ======================================================================================
# 0. 설정
# ======================================================================================
RUN_SHAP, RUN_LOGIT, RUN_ANCHOR, RUN_LIME = True, True, True, True
QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"        # 점검용: 표본·사례 수 축소

RAW = "path/to/KCHS_data/"
F24, F25 = RAW + "r_df24.sas7bdat", RAW + "r_df25.sas7bdat"
BASE = "path/to/output/"
STEP4_MODELS = BASE + "Step4_FinalModels/models/"
OUT_DIR = BASE + "Step7_Interpretability/" + ("quick/" if QUICK else "")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
N_PER_GROUP = 2 if QUICK else 5          # Anchor·LIME 위험군별 사례 수
ANCHOR_THRESHOLD = 0.95                  # 목표 precision (기존 분석과 동일)
ANCHOR_MAX_SIZE = 5
BEESWARM_N = 5000 if QUICK else 20000    # beeswarm 그림용 무작위 표본 (그림만; 수치는 전체 사용)

# ======================================================================================
# 1. 변수 정의 (Step 4와 같은 순서) + 표시 이름 + 원변수 + 영역
# ======================================================================================
REGIONAL_BIN = ["c_Suicide", "c_Hyper", "c_Diab", "c_Park", "c_Sports", "c_Culture"]
INDIV_BIN = ["sm_a0100", "SHS_home", "SHS_exp_home", "SHS_exp_workplace", "dr_a0500", "ph_a0500",
             "PA_MSC", "nu_a0200", "nu_c0300", "nu_c0400", "ob_a0203", "ob_b0100",
             "Subjective_body_type", "mta_clinic", "ct_a0100", "Injury_Poison"]
OVERLAP = ["ql_a0100", "mt_a0100", "Life_Satisfaction", "il_a0200", "il_b0200", "sr_a0500"]
DUMMIES = [("Sleep_time", [1, 3]), ("age_10", ["40-49", "50-59", "60-69", "70+"]),
           ("income", ["2M_less", "2M-4M", "4M-6M"]), ("working", ["Y"]), ("sex", [1]),
           ("c_Elderly", [1, 2]), ("c_Fiscal", [1, 2]), ("c_Traffic", [1, 2]), ("c_Docs", [1, 2])]
AGE = ["age_10_40-49", "age_10_50-59", "age_10_60-69", "age_10_70+"]
SOCIO = AGE + ["income_2M_less", "income_2M-4M", "income_4M-6M", "working_Y", "sex_1"]
REGIONAL = REGIONAL_BIN + ["c_Elderly_1", "c_Elderly_2", "c_Fiscal_1", "c_Fiscal_2",
                           "c_Traffic_1", "c_Traffic_2", "c_Docs_1", "c_Docs_2"]
PRACTICAL = INDIV_BIN + ["Sleep_time_1", "Sleep_time_3"] + SOCIO + REGIONAL + OVERLAP

# 더미(모델 입력) → (원변수 표시명, 영역)
#   영역: 결과근접(겹침) 변수 / 인구사회 / 건강행태 / 체중·건강상태 / 보건의료 이용 /
#         지역-보건결과 / 지역-물리적 인프라 / 지역-사회경제·안전
VAR_INFO = {
    "ql_a0100": ("Self-rated health (poor)", "Outcome-proximate"),
    "mt_a0100": ("Perceived stress (high)", "Outcome-proximate"),
    "Life_Satisfaction": ("Life dissatisfaction", "Outcome-proximate"),
    "il_a0200": ("Diagnosed hypertension", "Outcome-proximate"),
    "il_b0200": ("Diagnosed diabetes", "Outcome-proximate"),
    "sr_a0500": ("Unmet medical needs", "Outcome-proximate"),
    "age_10": ("Age group", "Sociodemographic"), "income": ("Household income", "Sociodemographic"),
    "working": ("Employment", "Sociodemographic"), "sex": ("Sex", "Sociodemographic"),
    "sm_a0100": ("Current smoking", "Health behaviors"), "SHS_home": ("Indoor smoking at home", "Health behaviors"),
    "SHS_exp_home": ("SHS exposure at home", "Health behaviors"),
    "SHS_exp_workplace": ("SHS exposure at workplace", "Health behaviors"),
    "dr_a0500": ("High-risk drinking", "Health behaviors"), "ph_a0500": ("Moderate physical activity", "Health behaviors"),
    "PA_MSC": ("Muscle-strengthening activity", "Health behaviors"), "nu_a0200": ("Regular breakfast", "Health behaviors"),
    "nu_c0300": ("Nutrition label awareness", "Health behaviors"), "nu_c0400": ("Nutrition label use", "Health behaviors"),
    "Sleep_time": ("Sleep duration", "Health behaviors"),
    "ob_a0203": ("Obesity (BMI ≥25)", "Body weight and health status"),
    "ob_b0100": ("Weight control attempts", "Body weight and health status"),
    "Subjective_body_type": ("Perceived overweight", "Body weight and health status"),
    "Injury_Poison": ("Injury/poisoning", "Body weight and health status"),
    "mta_clinic": ("Mental health counseling", "Health service use"),
    "ct_a0100": ("Health center use", "Health service use"),
    "c_Suicide": ("Reg. suicide mortality", "Regional: health outcomes"),
    "c_Hyper": ("Reg. hypertension mortality", "Regional: health outcomes"),
    "c_Diab": ("Reg. diabetes mortality", "Regional: health outcomes"),
    "c_Park": ("Reg. park area", "Regional: physical infrastructure"),
    "c_Sports": ("Reg. sports facility area", "Regional: physical infrastructure"),
    "c_Culture": ("Reg. cultural infrastructure", "Regional: physical infrastructure"),
    "c_Elderly": ("Reg. older adults living alone", "Regional: socioeconomic and safety"),
    "c_Fiscal": ("Reg. fiscal independence", "Regional: socioeconomic and safety"),
    "c_Traffic": ("Reg. traffic safety", "Regional: socioeconomic and safety"),
    "c_Docs": ("Reg. physician density", "Regional: socioeconomic and safety"),
}
DUMMY_LABEL = {"Sleep_time_1": "Sleep ≤5 h", "Sleep_time_3": "Sleep >8 h", "age_10_40-49": "Age 40–49",
               "age_10_50-59": "Age 50–59", "age_10_60-69": "Age 60–69", "age_10_70+": "Age ≥70",
               "income_2M_less": "Income <2M KRW", "income_2M-4M": "Income 2M–4M KRW",
               "income_4M-6M": "Income 4M–6M KRW", "working_Y": "Employed", "sex_1": "Male",
               "c_Elderly_1": "Reg. older adults alone: mid", "c_Elderly_2": "Reg. older adults alone: high",
               "c_Fiscal_1": "Reg. fiscal independence: mid", "c_Fiscal_2": "Reg. fiscal independence: low",
               "c_Traffic_1": "Reg. traffic safety: mid", "c_Traffic_2": "Reg. traffic safety: low",
               "c_Docs_1": "Reg. physician density: mid", "c_Docs_2": "Reg. physician density: low"}

def raw_var(col):
    for v, _ in DUMMIES:
        if col.startswith(v + "_"):
            return v
    return col

def label(col):
    return DUMMY_LABEL.get(col, VAR_INFO[raw_var(col)][0])

# ======================================================================================
# 2. 자료·모델
# ======================================================================================
def load(path):
    df = pd.read_sas(path, format="sas7bdat", encoding="cp949")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df.reset_index(drop=True)

def build_X(df):
    X = pd.DataFrame(index=df.index)
    for v in INDIV_BIN + REGIONAL_BIN + OVERLAP:
        X[v] = df[v].astype(float)
    for v, levels in DUMMIES:
        for lv in levels:
            X[f"{v}_{lv}"] = ((df[v].astype(str) == lv) if isinstance(lv, str)
                              else (df[v].astype(float) == lv)).astype(float)
    assert X.isna().sum().sum() == 0
    return X[PRACTICAL].astype(np.float32)

def load_model(name):
    with open(STEP4_MODELS + f"{name}.pkl", "rb") as fh:
        return pickle.load(fh)["model"]

# ======================================================================================
# 3. SHAP (CatBoost 내장 TreeSHAP) — 더미 / 원변수 / 영역 단위
# ======================================================================================
def grouped_importance(S, groups):
    """묶음 중요도 = mean_i | Σ_{j∈g} SHAP_ij |  (개인별로 먼저 합한 뒤 절댓값의 평균)
       ※ 같은 변수의 더미끼리는 부호가 반대인 경우가 많아(예: '중간' 더미 +, '낮음' 더미 −)
         합친 값이 단일 더미의 mean|SHAP|보다 작을 수 있음 — 이것이 올바른 묶음 효과임"""
    out = {}
    for g, cols in groups.items():
        out[g] = float(np.abs(S[:, cols].sum(axis=1)).mean())
    return pd.Series(out).sort_values(ascending=False)

def run_shap(model, X25, d25):
    print("\n[SHAP] 2025 전체에 대해 TreeSHAP 계산 중 ...")
    t0 = time.time()
    sv = model.get_feature_importance(Pool(X25), type="ShapValues")        # n × (p+1), 마지막 열 = 기댓값
    S, base = sv[:, :-1], sv[0, -1]
    print(f"  완료 {time.time()-t0:.0f}초, 기댓값(log-odds) = {base:.4f}")
    cols = list(X25.columns); idx = {c: i for i, c in enumerate(cols)}

    # (a) 더미(모델 입력) 단위
    dummy = pd.DataFrame({"Feature": cols, "Label": [label(c) for c in cols],
                          "Original_variable": [VAR_INFO[raw_var(c)][0] for c in cols],
                          "Domain": [VAR_INFO[raw_var(c)][1] for c in cols],
                          "Mean_abs_SHAP": np.abs(S).mean(axis=0),
                          "Mean_SHAP_if_1": [S[X25[c].to_numpy() == 1, i].mean() if (X25[c] == 1).any() else np.nan
                                             for i, c in enumerate(cols)],
                          "Mean_SHAP_if_0": [S[X25[c].to_numpy() == 0, i].mean() if (X25[c] == 0).any() else np.nan
                                             for i, c in enumerate(cols)],
                          "Prevalence_of_1": X25.mean(axis=0).to_numpy()}).sort_values("Mean_abs_SHAP", ascending=False)

    # (b) 원변수 단위 (연령 4개 더미 → 연령, 소득 3개 → 소득, 지역 3분위 2개 → 해당 지표)
    var_groups = {}
    for c in cols:
        var_groups.setdefault(raw_var(c), []).append(idx[c])
    var_imp = grouped_importance(S, var_groups)
    var_tab = pd.DataFrame({"Variable": var_imp.index, "Label": [VAR_INFO[v][0] for v in var_imp.index],
                            "Domain": [VAR_INFO[v][1] for v in var_imp.index],
                            "n_dummies": [len(var_groups[v]) for v in var_imp.index],
                            "Grouped_mean_abs_SHAP": var_imp.values})
    var_tab["Share_of_sum_pct"] = 100 * var_tab.Grouped_mean_abs_SHAP / var_tab.Grouped_mean_abs_SHAP.sum()
    var_tab["Rank"] = np.arange(1, len(var_tab) + 1)

    # (c) 영역 단위 (+ 지역지표 전체)
    dom_groups = {}
    for c in cols:
        dom_groups.setdefault(VAR_INFO[raw_var(c)][1], []).append(idx[c])
    dom_groups["(All regional indicators)"] = [idx[c] for c in REGIONAL]
    dom_groups["(All individual-level predictors)"] = [idx[c] for c in cols if c not in REGIONAL]
    dom_imp = grouped_importance(S, dom_groups)
    main_dom = [g for g in dom_imp.index if not g.startswith("(")]
    dom_tab = pd.DataFrame({"Domain": dom_imp.index, "n_variables": [
        len({raw_var(cols[i]) for i in dom_groups[g]}) for g in dom_imp.index],
        "Grouped_mean_abs_SHAP": dom_imp.values})
    tot = dom_tab[dom_tab.Domain.isin(main_dom)].Grouped_mean_abs_SHAP.sum()
    dom_tab["Share_of_sum_of_domains_pct"] = 100 * dom_tab.Grouped_mean_abs_SHAP / tot

    # (d) 방향: 원변수 수준별 평균 SHAP(log-odds) — 해석용
    dir_rows = []
    for v, ii in var_groups.items():
        g = S[:, ii].sum(axis=1)
        if v in dict(DUMMIES):
            levels = d25[v].astype(str).str.replace(r"\.0$", "", regex=True)
        else:
            levels = X25[v].astype(int).astype(str)
        for lv, sub in pd.Series(g).groupby(levels.to_numpy()):
            dir_rows.append({"Variable": v, "Label": VAR_INFO[v][0], "Level": lv, "n": len(sub),
                             "Mean_SHAP_logodds": sub.mean()})
    dir_tab = pd.DataFrame(dir_rows)

    plot_bars(var_tab, dom_tab)
    try:
        import shap
        rng = np.random.default_rng(SEED); s = rng.choice(len(X25), min(BEESWARM_N, len(X25)), replace=False)
        shap.summary_plot(S[s], X25.iloc[s].to_numpy(), feature_names=[label(c) for c in cols],
                          max_display=20, show=False, plot_size=(8, 7))
        plt.title("SHAP values of the main model (2025 KCHS; random sample)", fontsize=11)
        plt.savefig(OUT_DIR + "Fig_SHAP_beeswarm.png", dpi=300, bbox_inches="tight"); plt.close()
    except Exception as e:
        print("  beeswarm 그림 생략:", e)
    return dummy, var_tab, dom_tab, dir_tab, base

DOMAIN_COLOR = {"Outcome-proximate": "#f47230", "Sociodemographic": "#257de0", "Health behaviors": "#00b894",
                "Body weight and health status": "#f2a600", "Health service use": "#6a4ce2",
                "Regional: health outcomes": "#8c8c8c", "Regional: physical infrastructure": "#8c8c8c",
                "Regional: socioeconomic and safety": "#8c8c8c"}

def plot_bars(var_tab, dom_tab):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.5), gridspec_kw={"width_ratios": [1.25, 1]})
    v = var_tab.iloc[::-1]
    ax = axes[0]
    ax.barh(v.Label, v.Grouped_mean_abs_SHAP, color=[DOMAIN_COLOR[d] for d in v.Domain], height=0.7)
    ax.set_xlabel("Mean |SHAP| (log-odds), dummies of each variable combined")
    ax.set_title("(a) Variable-level importance", fontsize=11, loc="left")
    ax.tick_params(axis="y", labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
               ["#f47230", "#257de0", "#00b894", "#f2a600", "#6a4ce2", "#8c8c8c"]]
    ax.legend(handles, ["Outcome-proximate", "Sociodemographic", "Health behaviors",
                        "Body weight and health status", "Health service use", "Regional indicators"],
              frameon=False, fontsize=8, loc="lower right")
    d = dom_tab[~dom_tab.Domain.str.startswith("(")].iloc[::-1]
    ax = axes[1]
    ax.barh(d.Domain, d.Grouped_mean_abs_SHAP, color=[DOMAIN_COLOR[x] for x in d.Domain], height=0.6)
    for y, (val, sh) in enumerate(zip(d.Grouped_mean_abs_SHAP, d.Share_of_sum_of_domains_pct)):
        ax.text(val, y, f"  {sh:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Mean |SHAP| (log-odds), predictors of each domain combined\n(labels: % of the sum across domains)")
    ax.set_title("(b) Domain-level importance", fontsize=11, loc="left")
    ax.tick_params(axis="y", labelsize=9); ax.set_xlim(0, d.Grouped_mean_abs_SHAP.max() * 1.25)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="x", color="#eeeeee", lw=0.6)
    fig.tight_layout(); fig.savefig(OUT_DIR + "Fig_SHAP_grouped.png", dpi=300); plt.close(fig)

# ======================================================================================
# 4. 로지스틱 회귀 오즈비 (Practical, 2024, 시군구 군집-강건 표준오차)
# ======================================================================================
def run_logit(X24, y24, g24):
    print("\n[Logistic] 오즈비 추정 중 ...")
    fit = sm.Logit(y24.to_numpy(), sm.add_constant(X24.astype(float))).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(g24)[0]})
    ci = fit.conf_int()
    tab = pd.DataFrame({"Feature": fit.params.index, "Coef": fit.params.values,
                        "OR": np.exp(fit.params.values), "OR_lo": np.exp(ci[0].values), "OR_hi": np.exp(ci[1].values),
                        "P": fit.pvalues.values})
    tab = tab[tab.Feature != "const"].copy()
    tab.insert(1, "Label", [label(c) for c in tab.Feature])
    tab.insert(2, "Domain", [VAR_INFO[raw_var(c)][1] for c in tab.Feature])
    tab.insert(3, "Reference", [{"age_10": "30–39", "income": "≥6M KRW", "working": "Not employed", "sex": "Female",
                                 "Sleep_time": "5–8 h", "c_Elderly": "low", "c_Fiscal": "high", "c_Traffic": "high",
                                 "c_Docs": "high"}.get(raw_var(c), "No") for c in tab.Feature])
    return tab

# ======================================================================================
# 5. Anchor (+ 2025 자료에서의 경험적 평가) / LIME
# ======================================================================================
VALUE_NAMES = ["No", "Yes"]

def pick_instances(p):
    """위험군별 무작위 사례: 고위험(예측 상위 5%), 저위험(하위 5%), 경계(0.45–0.55)"""
    rng = np.random.default_rng(SEED)
    hi, lo = np.quantile(p, [0.95, 0.05])
    pools = {"High risk (top 5%)": np.flatnonzero(p >= hi), "Low risk (bottom 5%)": np.flatnonzero(p <= lo),
             "Borderline (0.45–0.55)": np.flatnonzero((p >= 0.45) & (p <= 0.55))}
    return {g: rng.choice(ix, min(N_PER_GROUP, len(ix)), replace=False) for g, ix in pools.items()}

def run_anchor_lime(model, X24, X25, y25, p25):
    cols = list(X25.columns); names = [label(c) for c in cols]
    A24 = X24.to_numpy().astype(int); A25 = X25.to_numpy().astype(int)
    predict_cls = lambda a: (model.predict_proba(np.asarray(a, dtype=np.float32))[:, 1] >= 0.5).astype(int)
    pred25 = (p25 >= 0.5).astype(int)
    picks = pick_instances(p25)
    rows, lime_rows = [], []
    if RUN_ANCHOR:
        from anchor import anchor_tabular
        explainer = anchor_tabular.AnchorTabularExplainer(
            ["Full health", "Impaired"], names, A24, categorical_names={i: VALUE_NAMES for i in range(len(cols))})
    if RUN_LIME:
        import lime.lime_tabular
        lime_exp = lime.lime_tabular.LimeTabularExplainer(
            A24, feature_names=names, class_names=["Full health", "Impaired"], categorical_features=list(range(len(cols))),
            categorical_names={i: VALUE_NAMES for i in range(len(cols))}, discretize_continuous=False,
            random_state=SEED, mode="classification")
    n_imp, n_full = int((y25 == 1).sum()), int((y25 == 0).sum())
    for grp, ix in picks.items():
        for k, i in enumerate(ix, 1):
            x = A25[i]; cls = int(pred25[i])
            row = {"Risk_group": grp, "Case": k, "Row_2025": int(i), "Predicted_probability": float(p25[i]),
                   "Predicted_class": ["Full health", "Impaired"][cls], "Observed_outcome": ["Full health", "Impaired"][int(y25[i])]}
            if RUN_ANCHOR:
                t0 = time.time(); np.random.seed(SEED)
                exp = explainer.explain_instance(x, predict_cls, threshold=ANCHOR_THRESHOLD, max_anchor_size=ANCHOR_MAX_SIZE)
                feats = list(exp.features())
                rule = " AND ".join(exp.names()) if feats else "(empty anchor: prediction holds for most of the data)"
                # --- 2025 전체에서의 경험적 평가 ---
                cover = np.all(A25[:, feats] == x[feats], axis=1) if feats else np.ones(len(A25), bool)
                nc = int(cover.sum())
                row.update({
                    "Anchor_rule": rule, "Rule_length": len(feats),
                    "Anchor_precision_reported": float(exp.precision()),      # 알고리즘이 섭동표본으로 추정한 값
                    "Anchor_coverage_reported": float(exp.coverage()),
                    "Met_precision_target_0.95": bool(exp.precision() >= ANCHOR_THRESHOLD),
                    "n_covered_2025": nc, "Coverage_2025_pct": 100 * nc / len(A25),
                    # 경험적 precision = 규칙 해당자 중 모델이 같은 클래스로 예측한 비율 (모델 충실도; PPV 아님)
                    "Model_agreement_2025": float((pred25[cover] == cls).mean()) if nc else np.nan,
                    # 실제 결과 기준 지표
                    "Observed_prevalence_impaired_in_covered": float(y25[cover].mean()) if nc else np.nan,
                    "Share_of_all_impaired_captured_pct": 100 * float(y25[cover].sum()) / n_imp,
                    "Share_of_all_full_health_captured_pct": 100 * float((1 - y25[cover]).sum()) / n_full,
                    "Anchor_seconds": round(time.time() - t0, 1)})
                print(f"  [{grp} #{k}] p={p25[i]:.3f} → {rule}  | prec={exp.precision():.3f}, "
                      f"2025 coverage={100*nc/len(A25):.2f}%, observed impaired={row['Observed_prevalence_impaired_in_covered']:.3f}")
            if RUN_LIME:
                le = lime_exp.explain_instance(x, lambda a: model.predict_proba(np.asarray(a, dtype=np.float32)),
                                               num_features=10)
                for cond, w in le.as_list():
                    lime_rows.append({"Risk_group": grp, "Case": k, "Row_2025": int(i),
                                      "Predicted_probability": float(p25[i]), "Condition": cond, "LIME_weight": w})
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(lime_rows)

# ======================================================================================
if __name__ == "__main__":
    t_all = time.time()
    d24, d25 = load(F24), load(F25)
    X24, X25 = build_X(d24), build_X(d25)
    y24, y25 = d24["EQ_5D_bin"].astype(int), d25["EQ_5D_bin"].astype(int).to_numpy()
    model = load_model("Practical__CatBoost")
    p25 = model.predict_proba(X25)[:, 1]
    print(f"2025 n={len(y25):,}, 메인 모델 평균 예측 {p25.mean():.4f}, 관측 {y25.mean():.4f}")
    sheets = {}
    if RUN_SHAP:
        dummy, var_tab, dom_tab, dir_tab, base = run_shap(model, X25, d25)
        sheets.update({"SHAP_variable_level": var_tab, "SHAP_domain_level": dom_tab,
                       "SHAP_dummy_level": dummy, "SHAP_direction_by_level": dir_tab})
    if RUN_LOGIT:
        sheets["Logistic_OR_2024"] = run_logit(X24, y24, d24["signgu_code"].astype(str))
    if RUN_ANCHOR or RUN_LIME:
        print("\n[Anchor / LIME]")
        anc, lim = run_anchor_lime(model, X24, X25, y25, p25)
        sheets["Anchor_rules_evaluated"] = anc
        if len(lim): sheets["LIME_top10"] = lim
    info = pd.DataFrame({"Item": ["Model", "SHAP data", "SHAP grouping rule", "Anchor settings",
                                  "Anchor case selection", "Anchor precision vs PPV"],
                         "Value": ["Practical feature set, CatBoost (Step 4 final model)",
                                   f"2025 KCHS, all n={len(y25):,}; CatBoost TreeSHAP (log-odds scale)",
                                   "Group importance = mean over persons of |sum of SHAP values of the dummies in the group|",
                                   f"threshold={ANCHOR_THRESHOLD}, max_anchor_size={ANCHOR_MAX_SIZE}, classifier threshold 0.5, "
                                   "binary features treated as categorical",
                                   f"{N_PER_GROUP} random cases per risk group (top 5%, bottom 5%, predicted 0.45–0.55), seed {SEED}",
                                   "Anchor precision = agreement with the model's predicted class (fidelity); "
                                   "observed prevalence among covered persons is reported separately"]})
    with pd.ExcelWriter(OUT_DIR + "Step7_results.xlsx") as w:
        info.to_excel(w, sheet_name="Info", index=False)
        for k, v in sheets.items():
            v.round(5).to_excel(w, sheet_name=k[:31], index=False)
    if RUN_SHAP:
        pd.set_option("display.width", 200)
        print("\n== 영역 단위\n", dom_tab.round(4).to_string(index=False))
        print("\n== 원변수 단위 (상위 15)\n", var_tab.head(15).round(4).to_string(index=False))
    print(f"\n완료: {(time.time()-t_all)/60:.1f}분, 저장: {OUT_DIR}")
