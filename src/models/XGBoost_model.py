import numpy as np
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
from category_encoders import TargetEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, mean_squared_error
from xgboost import XGBRegressor
import A_data_preprocessing as dp

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
from category_encoders import TargetEncoder
from xgboost import XGBRegressor

import A_data_preprocessing as dp  # 사용자 정의 전처리


def prepare_for_xgboost(df: pd.DataFrame, raw_features: list) -> pd.DataFrame:
    """
    XGBoost 파이프라인에 넘기기 전, 원본(raw) feature만 뽑아주는 함수
    - df 에 raw_features 모두 존재하는지 확인
    - 필요한 컬럼만 순서대로 반환
    """
    df = df.copy()
    missing = [f for f in raw_features if f not in df.columns]
    if missing:
        raise KeyError(f"❌ prepare_for_xgboost: df에 누락된 raw_features: {missing}")
    # sub_address_merged 등 문자열 컬럼은 str 타입으로
    for col in raw_features:
        if df[col].dtype == object or col in ['sub_address_merged', 'address_gu', 'weekday', 'month']:
            df[col] = df[col].astype(str)
    out = df[raw_features].copy()
    # 차원 체크
    if out.shape[1] != len(raw_features):
        raise ValueError(f"❌ prepare_for_xgboost: 출력 차원 {out.shape[1]} != 기대 {len(raw_features)}")
    return out


def XGBoost_model_train(
    full_df: pd.DataFrame,
    raw_features: list,
    categorical_features: list,
    holdout_year: int = 2023,
    out_dir: str = "model_xgboost/orig"
):
    """
    XGBoost 모델 학습 (TargetEncoder 포함)
    """
    os.makedirs(out_dir, exist_ok=True)
    df = full_df.copy()
    df['year'] = pd.to_datetime(df['tm'], format='%Y%m%d').dt.year

    # 1) X / y
    X = prepare_for_xgboost(df, raw_features)
    y = df['call_count']

    # 2) CV 정의
    test_fold = np.where(df['year'] == holdout_year, 0, -1)
    cv = PredefinedSplit(test_fold)

    # 3) 파이프라인 정의
    pipe = Pipeline([
        ("te", TargetEncoder(cols=categorical_features, smoothing=0.3)),
        ("model", XGBRegressor(
            objective='reg:squarederror',
            random_state=42,
            n_jobs=-1
        ))
    ])

    # 4) 하이퍼파라미터 그리드
    param_grid = {
        "te__smoothing":       [0.1, 0.3, 0.5],
        "model__n_estimators": [100, 200],
        "model__max_depth":    [3, 5],
        "model__learning_rate":[0.05, 0.1]
    }
    scorer = make_scorer(lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)),
                         greater_is_better=False)

    gscv = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring=scorer,
        refit=True,
        verbose=1
    )
    gscv.fit(X, y)

    # 5) CV 결과 저장
    cv_df = pd.DataFrame(gscv.cv_results_)
    cv_df["RMSE"] = -cv_df["mean_test_score"]
    cv_df.to_csv(os.path.join(out_dir, "cv_results.csv"), index=False)

    # 6) 베스트 모델 & 로그
    best_pipe = gscv.best_estimator_
    print(f"[XGBoost] ▶ Best params: {gscv.best_params_}")
    print(f"[XGBoost] ▶ Best CV RMSE: {-gscv.best_score_:.4f}")

    # 7) Holdout 평가
    mask = df['year'] == holdout_year
    rmse_hold = np.sqrt(mean_squared_error(y[mask], best_pipe.predict(X[mask])))
    print(f"[XGBoost] ▶ Holdout Year {holdout_year} RMSE: {rmse_hold:.4f}")

    # 8) 모델 저장
    joblib.dump(best_pipe, os.path.join(out_dir, "original_best_pipeline.pkl"))

    # 9) feature_names 저장
    joblib.dump(raw_features, os.path.join(out_dir, "feature_names.pkl"))
    print(f"[XGBoost] ▶ Feature name list saved to {out_dir}/feature_names.pkl")

    return best_pipe, cv_df, rmse_hold


def retrain_model_from_best_XGBoost(
    full_df: pd.DataFrame,
    raw_features: list,
    categorical_features: list,
    best_model_path: str = "model_xgboost/orig/original_best_pipeline.pkl",
    out_dir: str = "model_xgboost/retrained",
    merge_targets_path: str = "model_data_xgboost/merge_targets.pkl"
):
    """
    저장된 best_pipeline 설정으로 전체 데이터(2023 포함) 재학습
    """
    os.makedirs(out_dir, exist_ok=True)
    df = full_df.copy()

    # 1) sub_address_merged 재생성
    merge_targets = dp.load_merge_targets(merge_targets_path)
    df = dp.group_address_for_test(df, merge_targets)

    # 2) X / y
    X = prepare_for_xgboost(df, raw_features)
    y = df["call_count"]

    # 3) 기존 best 파라미터 로드
    best_pipe = joblib.load(best_model_path)
    te_smooth  = best_pipe.named_steps['te'].get_params()['smoothing']
    xgb_params = best_pipe.named_steps['model'].get_params()

    # 4) 파이프라인 재구성
    pipe = Pipeline([
        ("te", TargetEncoder(cols=categorical_features, smoothing=te_smooth)),
        ("model", XGBRegressor(
            objective='reg:squarederror',
            random_state=42,
            n_jobs=-1,
            n_estimators=xgb_params['n_estimators'],
            max_depth=xgb_params['max_depth'],
            learning_rate=xgb_params['learning_rate']
        ))
    ])

    # 5) 전체 데이터로 재학습 & 저장
    pipe.fit(X, y)
    joblib.dump(pipe, os.path.join(out_dir, "retrained_pipeline.pkl"))
    print(f"[XGBoost] ▶ Retrained model saved to {out_dir}/retrained_pipeline.pkl")

    # 6) feature_names 동기화
    joblib.dump(raw_features, os.path.join(out_dir, "feature_names.pkl"))
    print(f"[XGBoost] ▶ Feature name list saved to {out_dir}/feature_names.pkl")

    return pipe


def start_xgboost(
    train_call119_df: pd.DataFrame,
    train_cat119_df: pd.DataFrame,
    raw_features: list = None
):
    # 1) 전처리
    full_df = dp.train_data_preprocessing(train_call119_df, train_cat119_df)

    # 2) merge_targets 저장 + sub_address_merged 생성
    dp.extract_and_save_merge_targets(full_df, save_path="model_data_xgboost/merge_targets.pkl")
    full_df = dp.group_address_for_train(full_df.copy())

    # 3) raw_features 기본값
    if raw_features is None:
        raw_features = [
            'ws_ins_max','rn_day','is_weekend',
            'month_sin','month_cos','is_holiday',
            'temp_range','cat_구급','cat_구조','cat_화재',
            'sub_address_merged'
        ]
    categorical_features = ['sub_address_merged']

    # 4) 학습
    best_pipe, cv_df, hold_rmse = XGBoost_model_train(
        full_df=full_df,
        raw_features=raw_features,
        categorical_features=categorical_features,
        holdout_year=2023,
        out_dir="model_xgboost/orig"
    )

    # 5) 재학습
    retrained_pipe = retrain_model_from_best_XGBoost(
        full_df=full_df,
        raw_features=raw_features,
        categorical_features=categorical_features,
        best_model_path="model_xgboost/orig/original_best_pipeline.pkl",
        out_dir="model_xgboost/retrained",
        merge_targets_path="model_data_xgboost/merge_targets.pkl"
    )

    # 6) 최종 feature list 반환
    feature_names = joblib.load("model_xgboost/orig/feature_names.pkl")
    return retrained_pipe, feature_names