# -*- coding: utf-8 -*-
"""
Revision Step 2. SMOTE 적용 여부 점검 (Reviewer 1, Major 5 대응)
------------------------------------------------------------------------------
리뷰어 지적: "SMOTE 모델의 O/E=1.017, Brier=0.1777이 리샘플링 없는 모델과 거의 같다.
            50:50으로 학습했다면 예측확률이 위로 치우쳐야 하는데, SMOTE가 실제로 적용됐는가?"

점검 내용 (원 분석과 동일한 자료·변수·하이퍼파라미터 사용: Practical, CatBoost 600/0.05/8)
  (1) SMOTE 전후 학습셋 클래스 수 → 실제로 50:50이 되었는지
  (2) SMOTE 합성 표본 중 0/1 변수(더미)에 소수점 값이 들어간 비율
      → 합성 표본이 실제 응답자와 '구별 가능한' 값을 갖는지
  (3) 세 가지 학습 방식 비교
      A. 리샘플링 없음
      B. SMOTE (원 분석)
      C. SMOTE 후 0/1 변수를 반올림(합성 표본을 실제와 구별 불가능하게 만듦)
     각각에 대해: 학습셋(실제 응답자) 평균 예측확률, 합성 표본 평균 예측확률,
                  2025 외부자료 평균 예측확률, O/E, Brier, AUROC, 보정 절편·기울기
  해석 가설: CatBoost(깊이 8)가 '소수점 더미 = 합성 = Impaired'라는 규칙을 학습해
            실제 응답자(정수 값)에 대해서는 원래 유병률 수준의 확률을 내놓았을 가능성.
            이 경우 B ≈ A, 그리고 C는 예측확률이 위로 치우쳐야 함.

실행 시간: CatBoost 3회 학습 (PC 사양에 따라 10–30분 내외)
출력: SAVE_PATH/Step2_SMOTE_check.xlsx
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, brier_score_loss
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier

SEED = 42
np.random.seed(SEED)

# ============================== 경로 설정 ==============================
# 원 분석 결과(O/E 1.017)를 재현·점검하는 것이 목적이므로 "원 분석 자료"를 사용합니다.
# 원 분석 자료(M_df24/M_df25) = step0 출력(M_df24_qlr/M_df25_qlr) 중 missing_flag = 0인 사람
RAW = "path/to/KCHS_data/"
TRAIN_FILE = RAW + "M_df24_qlr.sas7bdat"
TEST_FILE = RAW + "M_df25_qlr.sas7bdat"
SAVE_PATH = "path/to/output/"

# ============================== 자료·변수 (원 코드와 동일) ==============================
train_df = pd.read_sas(TRAIN_FILE, format="sas7bdat", encoding="cp949")
test_df = pd.read_sas(TEST_FILE, format="sas7bdat", encoding="cp949")
train_df = train_df[train_df["missing_flag"] == 0].reset_index(drop=True)
test_df = test_df[test_df["missing_flag"] == 0].reset_index(drop=True)

dummy_cols = ["Sleep_time", "age_10", "income", "working", "sex",
              "c_Elderly", "c_Fiscal", "c_Traffic", "c_Docs"]
tr = pd.get_dummies(train_df, columns=dummy_cols, dtype=int)
te = pd.get_dummies(test_df, columns=dummy_cols, dtype=int)

BASE_VARS = [
    "sm_a0100", "SHS_home", "SHS_exp_home", "SHS_exp_workplace",
    "dr_a0500", "ph_a0500", "PA_MSC", "nu_a0200", "nu_c0300", "nu_c0400",
    "ob_a0203", "ob_b0100", "Subjective_body_type", "Sleep_time_1.0", "Sleep_time_3.0",
    "mta_clinic", "ct_a0100", "Injury_Poison",
    "age_10_40-49", "age_10_50-59", "age_10_60-69", "age_10_70+",
    "income_2M_less", "income_2M-4M", "income_4M-6M", "working_Y", "sex_1.0",
    "c_Suicide", "c_Hyper", "c_Diab", "c_Park", "c_Sports", "c_Culture",
    "c_Elderly_1.0", "c_Elderly_2.0", "c_Fiscal_1.0", "c_Fiscal_2.0",
    "c_Traffic_1.0", "c_Traffic_2.0", "c_Docs_1.0", "c_Docs_2.0",
]
OVERLAP = ["ql_a0100", "mt_a0100", "Life_Satisfaction", "il_a0200", "il_b0200", "sr_a0500"]
COLS = BASE_VARS + OVERLAP            # Practical tier

X_tr = tr[COLS].astype(float)
y_tr = tr["EQ_5D_bin"].astype(int)
X_te = te.reindex(columns=COLS, fill_value=0).astype(float)
y_te = te["EQ_5D_bin"].astype(int)

# 모든 Practical 변수는 0/1 (더미 포함) → 이 점을 먼저 확인
binary_cols = [c for c in COLS if set(np.unique(X_tr[c])) <= {0.0, 1.0}]
print(f"0/1 변수 {len(binary_cols)}개 / 전체 {len(COLS)}개")

# ============================== (1) SMOTE 전후 클래스 수 ==============================
X_sm, y_sm = SMOTE(random_state=SEED).fit_resample(X_tr, y_tr)
n_real = len(X_tr)
is_syn = np.r_[np.zeros(n_real, bool), np.ones(len(X_sm) - n_real, bool)]   # imblearn은 합성 표본을 뒤에 붙임
X_syn = X_sm[is_syn]

counts = pd.DataFrame({
    "Stage": ["Before SMOTE", "After SMOTE"],
    "n_FullHealth(0)": [int((y_tr == 0).sum()), int((y_sm == 0).sum())],
    "n_Impaired(1)": [int((y_tr == 1).sum()), int((y_sm == 1).sum())],
    "Prevalence": [y_tr.mean(), y_sm.mean()],
    "n_synthetic": [0, int(is_syn.sum())],
})
print(counts)

# ============================== (2) 합성 표본의 소수점 값 ==============================
frac = (X_syn[binary_cols] % 1 != 0)
frac_summary = pd.DataFrame({
    "Item": ["Synthetic rows with >=1 non-0/1 value in a binary variable",
             "Mean number of such variables per synthetic row"],
    "Value": [frac.any(axis=1).mean(), frac.sum(axis=1).mean()],
})
frac_by_var = frac.mean().rename("Share_non_binary_in_synthetic").sort_values(ascending=False).reset_index()
frac_by_var.columns = ["Variable", "Share_non_binary_in_synthetic"]
print(frac_summary)

# ============================== (3) 세 가지 학습 방식 ==============================
def cal_int_slope(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return citl, slope

def cat():
    return CatBoostClassifier(iterations=600, learning_rate=0.05, depth=8, verbose=0, random_seed=SEED)

X_round = X_sm.copy(); X_round[binary_cols] = X_round[binary_cols].round()

designs = {
    "A. No resampling": (X_tr, y_tr, None),
    "B. SMOTE (original analysis)": (X_sm, y_sm, is_syn),
    "C. SMOTE + rounded binary variables": (X_round, y_sm, is_syn),
}
rows = []
for name, (Xf, yf, syn) in designs.items():
    print(f"학습 중: {name}")
    m = cat().fit(Xf, yf)
    p_real_tr = m.predict_proba(X_tr)[:, 1]
    p_syn = m.predict_proba(Xf[syn])[:, 1].mean() if syn is not None else np.nan
    p_te = m.predict_proba(X_te)[:, 1]
    citl, slope = cal_int_slope(y_te.values, p_te)
    rows.append({
        "Training design": name,
        "Training prevalence": yf.mean(),
        "Mean predicted, real 2024 respondents": p_real_tr.mean(),
        "Mean predicted, synthetic rows": p_syn,
        "Observed 2025 prevalence": y_te.mean(),
        "Mean predicted, 2025": p_te.mean(),
        "O/E (2025)": y_te.mean() / p_te.mean(),
        "Brier (2025)": brier_score_loss(y_te, p_te),
        "AUROC (2025)": roc_auc_score(y_te, p_te),
        "Calibration-in-the-large (2025)": citl,
        "Calibration slope (2025)": slope,
    })
res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(res.T)

with pd.ExcelWriter(SAVE_PATH + "Step2_SMOTE_check.xlsx") as w:
    counts.to_excel(w, sheet_name="1_class_counts", index=False)
    frac_summary.to_excel(w, sheet_name="2_synthetic_fraction", index=False)
    frac_by_var.to_excel(w, sheet_name="2b_by_variable", index=False)
    res.to_excel(w, sheet_name="3_designs", index=False)
print("저장 완료:", SAVE_PATH + "Step2_SMOTE_check.xlsx")
