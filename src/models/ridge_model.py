import A_data_preprocessing as dp

import numpy as np
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.linear_model import Ridge

def train_model(train_dataframe):

    # 2. 입력 변수 선택
    input_features = [
        'temp_mean',
        'humid_mean',
        'ws_ins_max',
        'rn_day',
        'is_weekend',
        'month_sin',
        'month_cos'
    ]

    # 3. 입력(X), 타겟(y) 구성
    train_dataframe = train_dataframe.dropna(subset=input_features + ['call_count'])
    X = train_dataframe[input_features].values
    y = train_dataframe['call_count'].values.astype(np.float32)

    # 4. CNN 입력 형태로 reshape
    X_cnn = X.reshape((X.shape[0], 1, X.shape[1], 1))  # (samples, height=1, width=7, channels=1)

    # 5. 데이터 분할 (train/test)
    X_train, X_val, y_train, y_val = train_test_split(X_cnn, y, test_size=0.2, random_state=42)

    # 6. 모델 구성
    model = Sequential([
        Conv2D(32, (1, 3), activation='relu', input_shape=(1, X.shape[1], 1)),
        Conv2D(64, (1, 2), activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1)  # 회귀 출력
    ])

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    # 7. 학습
    early_stop = EarlyStopping(patience=5, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=64,
        callbacks=[early_stop],
        verbose=1
    )

    return model

# 폐기 (데이터 누수 발생)
def data_split_train(
        full_df: pd.DataFrame,
        features: list = None,
        param_grid: dict = None,
        out_dir: str = "model_data"
):
    """
    시계열 CV를 이용한 Ridge 회귀 모델 학습 및 하이퍼파라미터 튜닝 함수.

    Args:
        full_df: 전처리 완료된 DataFrame. 'tm'은 datetime, 'call_count' 포함.
        features: 사용할 피처 리스트. None일 경우 기본 8개 사용.
        param_grid: GridSearchCV에 사용할 파라미터 그리드. None일 경우 {'alpha':[0.1,1.0,10.0]}.
        out_dir: 결과(모델 데이터, CV 리포트 등)를 저장할 디렉토리.

    Returns:
        best_model: 전체 데이터로 재학습된 최종 Ridge 모델.
        gscv: GridSearchCV 객체 (best_params_, cv_results_ 포함).
        X: 학습용 피처 DataFrame.
        y: 타겟 Series.
        cv_results: CV 결과를 DataFrame으로 정리한 것.
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1) feature 및 param_grid 설정
    if features is None:
        features = [
            'temp_mean', 'humid_mean', 'ws_ins_max', 'rn_day',
            'is_weekend', 'month_sin', 'month_cos', 'is_holiday'
        ]
    if param_grid is None:
        param_grid = {'alpha': [0.1, 1.0, 10.0]}

    # 2) 연도 태깅 및 X/y 분리
    full_df = full_df.copy()
    full_df['year'] = full_df['tm'].dt.year
    X = full_df[features]
    y = full_df['call_count']

    # 3) 커스텀 시계열 CV 폴드 생성
    years = sorted(full_df['year'].unique())
    cv_folds = []
    for val_year in years[1:]:
        train_idx = full_df[full_df['year'] < val_year].index.tolist()
        val_idx = full_df[full_df['year'] == val_year].index.tolist()
        cv_folds.append((train_idx, val_idx))

    # 4) RMSE 스코어러 정의
    rmse_scorer = make_scorer(
        lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)),
        greater_is_better=False
    )

    # 5) GridSearchCV 실행
    gscv = GridSearchCV(
        estimator=Ridge(),
        param_grid=param_grid,
        cv=cv_folds,
        scoring=rmse_scorer,
        refit=True,
        verbose=1
    )
    gscv.fit(X, y)

    print("▶ Best params:", gscv.best_params_)
    print("▶ CV RMSE:", -gscv.best_score_)

    # 6) CV 결과 저장
    cv_results = pd.DataFrame(gscv.cv_results_)
    cv_results.to_csv(os.path.join(out_dir, "cv_results.csv"), index=False)

    # 7) 최종 모델 재학습 on 전체 데이터
    best_model = gscv.best_estimator_
    best_model.fit(X, y)

    # 8) 연도별 전처리된 데이터 저장
    for yr in years:
        df_year = full_df[full_df['year'] == yr]
        df_year.to_csv(os.path.join(out_dir, f"full_df_{yr}.csv"), index=False)
        df_year.to_pickle(os.path.join(out_dir, f"full_df_{yr}.pkl"))

    return best_model, gscv, X, y, cv_results

#폐기 (데이터 누수 발생)
def enhanced_model_train(
    full_df: pd.DataFrame,
    features: list,
    holdout_year: int = None,
    out_dir: str = "model_ridge"
):
    """
    전처리된 full_df를 받아서,
    - 비선형·교호작용 피처(PolynomialFeatures) 포함
    - 표준화 + Ridge 회귀
    - 시계열 PredefinedSplit CV (holdout_year 지정 시)
    로 학습시키고, 결과 모델·CV 리포트·홀드아웃 점수를 반환합니다.

    Args:
        full_df: 전처리 완료된 DataFrame. 'call_count' 포함, 'tm'은 datetime.
        features: 사용할 원본 피처 리스트. (ex. ['temp_mean', 'rn_day_log', ...])
        holdout_year: 홀드아웃 검증용 연도 (None 이면 K-fold 스타일)
        out_dir: 결과 저장 디렉토리

    Returns:
        best_pipeline: 최종 학습된 Pipeline (preprocessor + model)
        cv_results: GridSearchCV 결과 DataFrame
        holdout_rmse: 홀드아웃 RMSE (holdout_year 지정 시), else None
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1) year 컬럼 추가, X/y 분리
    df = full_df.copy()
    df['year'] = df['tm'].dt.year
    X = df[features]
    y = df['call_count']

    # 2) CV 분할: PredefinedSplit 으로 holdout_year 제외
    if holdout_year is not None:
        test_fold = np.where(df['year']==holdout_year, 0, -1)
        cv = PredefinedSplit(test_fold)
    else:
        # holdout_year 지정 없으면 leave-one-year-out 스타일 CV
        years = sorted(df['year'].unique())
        cv = []
        for val in years[1:]:
            train_idx = df[df['year']<val].index
            val_idx   = df[df['year']==val].index
            cv.append((train_idx.tolist(), val_idx.tolist()))

    # 3) 전처리 & 폴리노미얼 조합 정의
    #    - numeric_features: 열거된 features 중 연속형만
    #    - 이 예시는 전부 연속형이라 모두 Poly 처리
    numeric_features = features
    preprocessor = ColumnTransformer([
        # StandardScaler → PolynomialFeatures(degree=2) 적용
        ("num", Pipeline([
            ("scale", StandardScaler()),
            ("poly",  PolynomialFeatures(degree=2, include_bias=False))
        ]), numeric_features),
        # 만약 범주형(예: month_1…month_12) 이 있다면 다음처럼 passthrough
        # ("cat", "passthrough", categorical_features)
    ], remainder="drop")  # 나머지는 드랍

    # 4) 전체 파이프라인: 전처리 + Ridge
    pipeline = Pipeline([
        ("pre", preprocessor),
        ("model", Ridge())
    ])

    # 5) 하이퍼파라미터 그리드
    param_grid = {
        "model__alpha": [0.1, 1.0, 10.0, 100.0],
        # 필요시 poly degree 도 조정 가능
        # "pre__num__poly__degree": [1,2,3]
    }

    # 6) RMSE 스코어러 정의
    rmse_scorer = make_scorer(
        lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)),
        greater_is_better=False
    )

    # 7) GridSearchCV 실행
    gscv = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=rmse_scorer,
        refit=True,
        verbose=1
    )
    gscv.fit(X, y)

    # 8) 결과 저장 및 출력
    cv_results = pd.DataFrame(gscv.cv_results_)
    cv_results["RMSE"] = -cv_results["mean_test_score"]
    cv_results.to_csv(os.path.join(out_dir, "cv_results.csv"), index=False)

    print("▶ Best params:", gscv.best_params_)
    print("▶ Best CV RMSE:", -gscv.best_score_)

    # 9) 홀드아웃 평가
    holdout_rmse = None
    if holdout_year is not None:
        mask = df["year"] == holdout_year
        X_hold, y_hold = X[mask], y[mask]
        preds = gscv.predict(X_hold)
        holdout_rmse = np.sqrt(mean_squared_error(y_hold, preds))
        print(f"▶ Holdout Year {holdout_year} RMSE: {holdout_rmse:.4f}")

    # 10) 최종 모델 저장
    joblib.dump(gscv.best_estimator_, os.path.join(out_dir, "best_pipeline.pkl"))

    return gscv.best_estimator_, cv_results, holdout_rmse

def slim_model_train_with_grouping(
    full_df: pd.DataFrame,
    features: list,
    numeric_features: list,
    categorical_features: list,
    holdout_year: int = None,
    poly_degrees: list = [1, 2],
    alphas: list = [0.1, 1.0, 10.0, 100.0],
    out_dir: str = "model_ridge"
):
    """
    Slim 피처 전용 강화 학습 함수
      - 연속형 numeric_features: StandardScaler → PolynomialFeatures
      - 나머지 features (범주형 or dummy): 그대로 passthrough
      - Ridge α, 다항 차수(degree) 동시 탐색
      - 시계열 PredefinedSplit CV (holdout_year 지정 시)
    Args:
        full_df: 'tm'(datetime), 'call_count' 포함된 전처리 DataFrame
        features: 모든 학습 피처 리스트 (numeric + 나머지)
        numeric_features: 다항특성 및 스케일링 적용할 연속형 열 이름 리스트
        holdout_year: 홀드아웃 검증용 연도 (None 이면 leave-one-year-out CV)
        poly_degrees: 탐색할 다항 차수 목록
        alphas: Ridge α 목록
        out_dir: 결과 저장 디렉토리
    Returns:
        best_pipe: 최종 학습된 Pipeline
        cv_results: CV 결과 DataFrame
        holdout_rmse: 홀드아웃 RMSE (holdout_year 지정 시), else None
    """
    os.makedirs(out_dir, exist_ok=True)


    # 1) 연도 태깅 & X/y 분리
    df = full_df.copy()
    df['year'] = df['tm'].dt.year
    X = df[features]
    y = df['call_count']

    # 2) CV 설정
    if holdout_year is not None:
        # holdout_year == validation fold, 나머지는 train
        test_fold = np.where(df['year'] == holdout_year, 0, -1)
        cv = PredefinedSplit(test_fold)
    else:
        # leave-one-year-out style CV
        years = sorted(df['year'].unique())
        cv = []
        for val in years[1:]:
            tr = df[df['year'] < val].index.tolist()
            va = df[df['year'] == val].index.tolist()
            cv.append((tr, va))

    # 3) ColumnTransformer: numeric→(scale→poly), 나머지 → passthrough
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(include_bias=False))
        ]), numeric_features),
        ("cat", OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ])

    # 4) 전체 Pipeline: 전처리 + Ridge
    pipe = Pipeline([
        ("pre", preprocessor),
        ("model", Ridge())
    ])

    # 5) 하이퍼파라미터 그리드
    param_grid = {
        "pre__num__poly__degree": poly_degrees,
        "model__alpha": alphas
    }

    # 6) Neg-RMSE 스코어러
    rmse_scorer = make_scorer(
        lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)),
        greater_is_better=False
    )

    # 7) GridSearchCV
    gscv = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring=rmse_scorer,
        refit=True,
        verbose=1
    )
    gscv.fit(X, y)

    # 8) CV 결과 저장 및 출력
    cv_results = pd.DataFrame(gscv.cv_results_)
    cv_results["RMSE"] = -cv_results["mean_test_score"]
    cv_results.to_csv(os.path.join(out_dir, "cv_results.csv"), index=False)
    print(f"▶ Best params: {gscv.best_params_}")
    print(f"▶ Best CV RMSE: {-gscv.best_score_:.4f}")

    # 9) 홀드아웃 평가
    holdout_rmse = None
    if holdout_year is not None:
        mask = df['year'] == holdout_year
        Xh, yh = X[mask], y[mask]
        preds = gscv.predict(Xh)
        holdout_rmse = np.sqrt(mean_squared_error(yh, preds))
        print(f"▶ Holdout Year {holdout_year} RMSE: {holdout_rmse:.4f}")

    # 10) 최종 모델 저장
    joblib.dump(gscv.best_estimator_, os.path.join(out_dir, "best_pipeline.pkl"))

    return gscv.best_estimator_, cv_results, holdout_rmse

def ridge_model_train(
    full_df: pd.DataFrame,
    features: list,
    numeric_features: list,
    holdout_year: int = None,
    poly_degrees: list = [1, 2],
    alphas: list = [0.1, 1.0, 10.0, 100.0],
    out_dir: str = "model_ridge/orig"
):
    """
    Ridge 모델 학습 (원본 sub_address 사용)
    - numeric_features: 다항 변환 + 스케일링
    - categorical_features: 나머지는 OneHot
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1) 연도 태깅 및 X/y 분리
    df = full_df.copy()
    df['year'] = pd.to_datetime(df['tm'], format='%Y%m%d').dt.year
    X = df[features]
    y = df['call_count']

    # 2) 범주형 피처 추출
    categorical_features = [f for f in features if f not in numeric_features]

    # 3) 시계열 CV 정의
    if holdout_year is not None:
        test_fold = np.where(df['year'] == holdout_year, 0, -1)
        cv = PredefinedSplit(test_fold)
    else:
        years = sorted(df['year'].unique())
        cv = [(df[df['year'] < y].index.tolist(),
               df[df['year'] == y].index.tolist())
              for y in years[1:]]

    # 4) 전처리 파이프라인 (남은 컬럼은 그대로 passthrough)
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("scale", StandardScaler()),
            ("poly",  PolynomialFeatures(include_bias=False))
        ]), numeric_features),
        ("cat", OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ], remainder="passthrough")

    pipe = Pipeline([
        ("pre", preprocessor),
        ("model", Ridge())
    ])

    # 5) 그리드 서치
    param_grid = {
        "pre__num__poly__degree": poly_degrees,
        "model__alpha": alphas
    }
    rmse_scorer = make_scorer(lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)),
                              greater_is_better=False)

    gscv = GridSearchCV(pipe, param_grid=param_grid, cv=cv,
                        scoring=rmse_scorer, refit=True, verbose=1)
    gscv.fit(X, y)

    # 6) CV 결과 저장
    cv_df = pd.DataFrame(gscv.cv_results_)
    cv_df["RMSE"] = -cv_df["mean_test_score"]
    cv_df.to_csv(f"{out_dir}/cv_results.csv", index=False)

    # 7) 베스트 모델 & 로그
    best_pipe = gscv.best_estimator_
    print(f"[Ridge] ▶ Best params: {gscv.best_params_}")
    print(f"[Ridge] ▶ Best CV RMSE: {-gscv.best_score_:.4f}")

    # 8) Holdout 평가
    hold_rmse = None
    if holdout_year is not None:
        mask = df['year'] == holdout_year
        hold_rmse = np.sqrt(mean_squared_error(y[mask], best_pipe.predict(X[mask])))
        print(f"[Ridge] ▶ Holdout Year {holdout_year} RMSE: {hold_rmse:.4f}")

    # 9) 모델 저장
    joblib.dump(best_pipe, f"{out_dir}/original_best_pipeline.pkl")

    # 10) 최종 feature 리스트 저장
    joblib.dump(features, f"{out_dir}/feature_names.pkl")
    print(f"[Ridge] ▶ Feature name list saved to {out_dir}/feature_names.pkl")

    return best_pipe, cv_df, hold_rmse


def retrain_model_from_best_ridge(
    full_df: pd.DataFrame,
    features: list,
    numeric_features: list,
    best_model_path: str = "model_ridge/orig/original_best_pipeline.pkl",
    out_dir: str = "model_ridge/retrained"
):
    """
    베스트 파라미터로 전체 데이터(2023 포함) 재학습
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1) 데이터 준비
    df = full_df.copy()
    df['year'] = pd.to_datetime(df['tm'], format='%Y%m%d').dt.year
    X = df[features]
    y = df['call_count']

    # 2) 저장된 best_pipeline 불러오기
    best_pipe = joblib.load(best_model_path)
    params = best_pipe.get_params()
    alpha = params['model__alpha']
    degree = params['pre__num__poly__degree']

    # 3) 동일한 전처리 + 모델 구성
    categorical_features = [f for f in features if f not in numeric_features]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=degree, include_bias=False))
        ]), numeric_features),
        ("cat", OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ], remainder="passthrough")

    pipe = Pipeline([
        ("pre", preprocessor),
        ("model", Ridge(alpha=alpha))
    ])

    # 4) 전체 데이터로 재학습 & 저장
    pipe.fit(X, y)
    joblib.dump(pipe, f"{out_dir}/retrained_pipeline.pkl")
    print(f"[Ridge] ▶ Retrained model saved to {out_dir}/retrained_pipeline.pkl")

    # 5) feature_names도 동기화
    joblib.dump(features, f"{out_dir}/feature_names.pkl")
    print(f"[Ridge] ▶ Feature name list saved to {out_dir}/feature_names.pkl")

    return pipe


def start_ridge(train_call119_df: pd.DataFrame, train_cat119_df: pd.DataFrame):
    # 1) 전처리
    full_df = dp.train_data_preprocessing(train_call119_df, train_cat119_df)

    # 2) 사용 피처 정의
    features_for_ridge = [
        'ws_ins_max','rn_day','is_weekend',
        'month_sin','month_cos','is_holiday',
        'temp_range','cat_구급','cat_구조','cat_화재'
    ]
    numeric_features = ['ws_ins_max','rn_day','temp_range']

    # 3) 학습
    best_pipe, cv_df, hold_rmse = ridge_model_train(
        full_df=full_df,
        features=features_for_ridge,
        numeric_features=numeric_features,
        holdout_year=2023,
        out_dir="model_ridge/orig"
    )

    # 4) 재학습
    retrained_pipe = retrain_model_from_best_ridge(
        full_df=full_df,
        features=features_for_ridge,
        numeric_features=numeric_features,
        best_model_path="model_ridge/orig/original_best_pipeline.pkl",
        out_dir="model_ridge/retrained"
    )

    # 5) 최종 feature list 로드
    feature_names = joblib.load("model_ridge/orig/feature_names.pkl")
    return retrained_pipe, feature_names