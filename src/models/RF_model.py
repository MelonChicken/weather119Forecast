import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import root_mean_squared_error, mean_squared_error
import joblib
import os

from A_data_preprocessing import rf_data_preprocessing  # 별도 전처리 모듈로 분리 가능

def start_rf(train_call119_df, train_cat119_df):
    """
    Random Forest 학습 전체 파이프라인:
    1. rf_data_preprocessing()으로 전처리된 full_df 생성
    2. 2020~2022년 데이터를 기반으로 교차검증 + 2023년 데이터로 홀드아웃 성능 평가
    3. 최종적으로 2020~2023 전체 데이터를 활용해 retrain
    4. retrained 모델과 사용된 피처 리스트 반환
    """

    # 1. 전처리된 전체 데이터프레임 생성
    full_df = rf_data_preprocessing(train_call119_df, train_cat119_df)

    # 2. 모델 입력용 피처 설정
    exclude_cols = ['tm', 'address_city', 'address_gu', 'sub_address', 'call_count']
    features_for_rf = full_df.drop(columns=exclude_cols).columns.tolist()
    target = 'call_count'

    # 3. 학습/평가용 데이터 분할 (2020~2022 vs 2023)
    df_train = full_df[full_df['tm'] < '2023-01-01'].copy()
    df_test = full_df[full_df['tm'].dt.year == 2023].copy()

    X_train = df_train.drop(columns=exclude_cols)
    y_train = df_train[target]
    X_test = df_test.drop(columns=exclude_cols)
    y_test = df_test[target]

    # 4. 범주형 인코딩 및 결측치 처리
    le = LabelEncoder()
    for X in [X_train, X_test]:
        if 'stn' in X.columns:
            X['stn'] = le.fit_transform(X['stn'])

    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    # 5. 교차검증 및 홀드아웃 성능 측정
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=1
    )
    cv_scores = -cross_val_score(rf, X_train_imp, y_train, cv=3, scoring='neg_root_mean_squared_error')
    rf.fit(X_train_imp, y_train)
    y_pred = rf.predict(X_test_imp)
    # RMSE 계산
    holdout_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"[RF] CV RMSE (2020-22): {cv_scores.mean():.4f}")
    print(f"[RF] Holdout RMSE (2023): {holdout_rmse:.4f}")

    # 6. 전체 데이터로 재학습
    X_full = full_df.drop(columns=exclude_cols)
    y_full = full_df[target]
    if 'stn' in X_full.columns:
        X_full['stn'] = le.fit_transform(X_full['stn'])
    X_full_imp = imputer.fit_transform(X_full)

    rf_retrained = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=1
    )
    rf_retrained.fit(X_full_imp, y_full)

    # 7. 모델 저장
    os.makedirs("model_rf", exist_ok=True)
    joblib.dump({'model': rf_retrained, 'features': features_for_rf}, "model_rf/rf_retrained.pkl")

    return rf_retrained, features_for_rf
