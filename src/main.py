import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

from A_data_preprocessing import (
    smart_read_csv,
    train_data_preprocessing,
    test_data_preprocessing,
    load_merge_targets,
    group_address_for_test,
    rf_data_preprocessing
)
from models.ridge_model import start_ridge
from models.XGBoost_model import start_xgboost
from models.RF_model import *
from H_predict_ensemble import (
    generate_oof_predictions,
    train_manual_stacking,
    predict_manual_stacking
)

def predict_and_save(model, features, test_full_df, orig_test_df, save_path):
    """
    주어진 model 과 features 로 test_full_df 에서 예측을 수행한 뒤,
    orig_test_df 의 'call_count'를 덮어쓰고 CSV로 저장합니다.
    """
    X_test = test_full_df[features]
    preds = model.predict(X_test)
    preds = np.round(np.clip(preds, 0, None)).astype(int)
    out = orig_test_df.copy()
    out["call_count"] = preds
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    out.to_csv(save_path, index=False, encoding="euc-kr")
    print(f"[Final] ✅ {save_path} 저장 완료")

# ─────────────────────────────────────────────────────────────────────
# 1) 학습: Ridge, XGBoost, RandomForest
# ─────────────────────────────────────────────────────────────────────
call119_df = smart_read_csv("../2.데이터/3.extractedFromNalseeMaru/call119_train.csv")
cat119_df  = smart_read_csv("../2.데이터/3.extractedFromNalseeMaru/cat119_train.csv")

# 각각 모델 훈련 + 재훈련 (2023 포함)
retrained_ridge, features_ridge = start_ridge(call119_df.copy(), cat119_df.copy())
retrained_xgb,   features_xgb   = start_xgboost(call119_df.copy(), cat119_df.copy())
retrained_rf,    features_rf    = start_rf(call119_df.copy(), cat119_df.copy())
# ─────────────────────────────────────────────────────────────────────
# 2) 테스트 데이터 예측 & 제출 생성
# ─────────────────────────────────────────────────────────────────────
orig_test = smart_read_csv("../2.데이터/4.test_data/test_call119.csv")
cat_test  = smart_read_csv("../2.데이터/4.test_data/test_cat119.csv")
test_full_df = test_data_preprocessing(orig_test.copy(), cat_test.copy())

# 2-1) Ridge
predict_and_save(
    model=retrained_ridge,
    features=features_ridge,
    test_full_df=test_full_df,
    orig_test_df=orig_test,
    save_path="results/submission_ridge.csv"
)

# 2-2) XGBoost
merge_targets = load_merge_targets("model_data_xgboost/merge_targets.pkl")
test_full_xgb = group_address_for_test(test_full_df.copy(), merge_targets)
predict_and_save(
    model=retrained_xgb,
    features=features_xgb,
    test_full_df=test_full_xgb,
    orig_test_df=orig_test,
    save_path="results/submission_xgboost.csv"
)


# 2-3) RandomForest
test_full_rf = rf_data_preprocessing(orig_test.copy(), cat_test.copy())
# RF는 피처 이름 없이 학습된 경우가 많으므로 .values 사용
sub_rf = orig_test.copy()
predict_and_save(
    model=retrained_rf,
    features=features_rf,
    test_full_df=test_full_rf,
    orig_test_df=orig_test,
    save_path="results/submission_rf.csv"
)

# ─────────────────────────────────────────────────────────────────────
# 3) 2020–2022 OOF 예측값 생성 → 메타 모델 학습
# ─────────────────────────────────────────────────────────────────────
# 3-1) OOF용 데이터 준비
df_oof = train_data_preprocessing(call119_df.copy(), cat119_df.copy())
df_oof['tm'] = pd.to_datetime(df_oof['tm'], format='%Y%m%d')
df_oof = df_oof[df_oof['tm'].dt.year < 2023].copy()
y_oof = df_oof['call_count'].values

X_oof_ridge = df_oof[features_ridge]

df_oof_xgb = group_address_for_test(df_oof.copy(), merge_targets)
X_oof_xgb  = df_oof_xgb[features_xgb]

df_oof_rf = rf_data_preprocessing(call119_df.copy(), cat119_df.copy())
df_oof_rf['tm'] = pd.to_datetime(df_oof_rf['tm'], format='%Y%m%d')
df_oof_rf = df_oof_rf[df_oof_rf['tm'].dt.year < 2023].copy()
X_oof_rf  = df_oof_rf[features_rf]

models = {
    'ridge': retrained_ridge,
    'xgb':   retrained_xgb,
    'rf':    retrained_rf,
}
X_dict = {
    'ridge': X_oof_ridge,
    'xgb':   X_oof_xgb,
    'rf':    X_oof_rf,
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = generate_oof_predictions(
    models, X_dict, y_oof, cv, save_prefix="oof_2020_22"
)

preds_ridge_oof = oof_preds['ridge']
preds_xgb_oof   = oof_preds['xgb']
preds_rf_oof    = oof_preds['rf']
y_train         = np.load("oof_2020_22_y_train.npy")

# 3-2) 메타 모델 학습 (RidgeCV)

# 2) 학습 및 저장
meta_model, train_rmse, coefs, intercept, X_meta = train_manual_stacking(
    [preds_ridge_oof, preds_rf_oof, preds_xgb_oof],
    y_train,
    alphas=[0.01,0.1,1.0,10.0],
    cv=5,
    save_path="model_stacking_retrained"
)

print(f"▶ Meta-model RMSE: {train_rmse:.4f}")
print(f"▶ Learned weights: {coefs}, intercept: {intercept}")

# ─────────────────────────────────────────────────────────────────────
# 4) 2023년 스태킹 모델 평가
# ─────────────────────────────────────────────────────────────────────
df_2023 = train_data_preprocessing(call119_df.copy(), cat119_df.copy())
df_2023_rf = rf_data_preprocessing(call119_df.copy(), cat119_df.copy())
df_2023['tm'] = pd.to_datetime(df_2023['tm'], format='%Y%m%d')
df_2023_rf['tm'] = pd.to_datetime(df_2023_rf['tm'], format='%Y%m%d')
df_2023 = df_2023[df_2023['tm'].dt.year == 2023].copy()
df_2023_rf = df_2023_rf[df_2023_rf['tm'].dt.year == 2023].copy()

X_2023_ridge = df_2023[features_ridge]
df_2023_xgb  = group_address_for_test(df_2023.copy(), merge_targets)
X_2023_xgb   = df_2023_xgb[features_xgb]
X_2023_rf    = df_2023_rf[features_rf]

preds_2023_ridge = retrained_ridge.predict(X_2023_ridge)
preds_2023_xgb   = retrained_xgb.predict(X_2023_xgb)
preds_2023_rf    = retrained_rf.predict(X_2023_rf.values)

y_2023 = df_2023['call_count'].values
y_meta_2023 = predict_manual_stacking(
    meta_model,
    [preds_2023_ridge, preds_2023_rf, preds_2023_xgb],
    clip_0=True,
    round_int=True
)
rmse_meta_2023 = np.sqrt(mean_squared_error(y_2023, y_meta_2023))
print(f"▶ Stacking RMSE on 2023: {rmse_meta_2023:.4f}")
