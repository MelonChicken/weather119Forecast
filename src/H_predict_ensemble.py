import numpy as np
import os
import joblib
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_predict
from typing import List, Tuple, Optional


def ensemble_predict_two(pred_ridge, pred_xgb, weight_baseline=None, y_true=None, clip_0=True, round_int=True):
    """
    두 모델 예측값을 가중 평균하여 앙상블 예측값을 생성

    Args:
        pred_ridge (array-like): Ridge 모델 예측값
        pred_xgb (array-like): XGBoost 모델 예측값
        weight_baseline (float): Ridge 가중치 (0 ~ 1). 기본 None
        y_true (array-like, optional): 실제값. 주어지면 RMSE도 반환
        clip_0 (bool): 음수 예측값을 0으로 클립
        round_int (bool): 정수로 반올림

    Returns:
        pred_ensemble: 최종 예측값 (np.array)
        rmse (float, optional): RMSE (y_true가 주어진 경우만)
    """
    if weight_baseline is None:
        weight_baseline = 0.5

    weight_xgb = 1 - weight_baseline
    pred_ensemble = weight_baseline * np.array(pred_ridge) + weight_xgb * np.array(pred_xgb)

    if clip_0:
        pred_ensemble = np.clip(pred_ensemble, 0, None)
    if round_int:
        pred_ensemble = np.round(pred_ensemble).astype(int)

    if y_true is not None:
        rmse = mean_squared_error(y_true, pred_ensemble, squared=False)
        return pred_ensemble, rmse

    else:
        return pred_ensemble


def find_best_ensemble_weight(pred_ridge, pred_xgb, y_true, weight_range=None, clip_0=True, round_int=True):
    """
    Ridge:XGBoost 가중치 조합 중 최적 RMSE를 주는 비율 탐색

    Args:
        pred_ridge: Ridge 모델 예측값
        pred_xgb: XGBoost 모델 예측값
        y_true: 실제값
        weight_range: Ridge 가중치 후보 리스트 (default: 0.0 ~ 1.0 사이 0.05 간격)
        clip_0: 음수값 0으로 클립할지 여부
        round_int: 정수로 반올림 여부

    Returns:
        best_weight: RMSE 최소인 Ridge 가중치
        best_rmse: 해당 RMSE 값
        rmse_list: (weight, rmse) 리스트
    """
    if weight_range is None:
        weight_range = np.linspace(0, 1, 21)

    rmse_list = []

    for w in weight_range:
        pred = w * np.array(pred_ridge) + (1 - w) * np.array(pred_xgb)
        if clip_0:
            pred = np.clip(pred, 0, None)
        if round_int:
            pred = np.round(pred).astype(int)
        rmse = np.sqrt(mean_squared_error(y_true, pred))
        rmse_list.append((w, rmse))

    best_idx = np.argmin([r[1] for r in rmse_list])
    best_weight, best_rmse = rmse_list[best_idx]

    return best_weight, best_rmse, rmse_list


def train_manual_stacking(
    preds_list: List[np.ndarray],
    y_true: np.ndarray,
    alphas: Optional[List[float]] = None,
    cv: int = 5,
    save_path: Optional[str] = None
) -> Tuple[
    RidgeCV,       # 메타 모델
    float,         # train RMSE
    np.ndarray,    # 계수
    float,         # 절편
    np.ndarray     # X_meta
]:
    """
    수동 스태킹 메타 모델 학습 (RidgeCV 사용)

    Args:
        preds_list: [pred_ridge, pred_rf, pred_xgb] 각 (n_samples,) shape
        y_true:     실제 타깃, (n_samples,)
        alphas:     RidgeCV에 사용할 α 후보 리스트
        cv:         내부 CV 폴드 수
        save_path:  (선택) 메타 모델·메타 정보 저장 폴더

    Returns:
        meta_model, rmse, coefs, intercept, X_meta
    """
    if alphas is None:
        alphas = [0.01, 0.1, 1.0, 10.0]

    # 길이 검증
    n = len(y_true)
    for i, p in enumerate(preds_list):
        if len(p) != n:
            raise ValueError(f"preds_list[{i}] 길이 {len(p)} ≠ y_true 길이 {n}")

    # 메타-특성 행렬 생성
    X_meta = np.vstack(preds_list).T  # (n_samples, n_models)

    # RidgeCV 학습 (store_cv_values 제거)
    meta = RidgeCV(
        alphas=alphas,
        scoring="neg_root_mean_squared_error",
        cv=cv
    )
    meta.fit(X_meta, y_true)

    # 학습 RMSE
    pred_meta = meta.predict(X_meta)
    rmse = np.sqrt(mean_squared_error(y_true, pred_meta))

    # 저장 옵션
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        joblib.dump(meta, os.path.join(save_path, "meta_model.pkl"))
        meta_info = {
            "coefs": meta.coef_.tolist(),
            "intercept": float(meta.intercept_),
            "alphas_tested": alphas,
            "chosen_alpha": float(meta.alpha_)
        }
        joblib.dump(meta_info, os.path.join(save_path, "meta_info.pkl"))
        print(f"✅ 메타 모델 및 정보 저장 완료: {save_path}")

    return meta, rmse, meta.coef_, float(meta.intercept_), X_meta


def predict_manual_stacking(
    meta_model,
    preds_list: list,
    clip_0: bool = True,
    round_int: bool = True
):
    """
    train_manual_stacking으로 학습된 메타 모델에 대해 예측 수행

    Args:
        meta_model: train_manual_stacking에서 반환된 RidgeCV 객체
        preds_list: [pred_ridge, pred_rf, pred_xgb] 형태의 리스트.
        clip_0:     False일 경우 음수 예측 허용
        round_int:  True면 정수 반올림 후 int 타입으로 반환

    Returns:
        final_pred: 메타 모델 예측값, shape=(n_samples,)
    """
    X_meta = np.vstack(preds_list).T
    pred = meta_model.predict(X_meta)

    if clip_0:
        pred = np.clip(pred, 0, None)
    if round_int:
        pred = np.round(pred).astype(int)

    return pred


def generate_oof_predictions(
    models: dict,
    X_dict: dict,
    y: np.ndarray,
    cv,
    save_prefix: str = "oof"
) -> dict:
    """
    cross_val_predict를 써서 각 모델의 OOF 예측을 만들고 npy로 저장합니다.

    Args:
        models:     {'ridge': ridge_pipeline, 'rf': rf_pipeline, 'xgb': xgb_pipeline} 식의 dict
        X_dict:     {'ridge': X_ridge, 'rf': X_rf, 'xgb': X_xgb} 식으로
                    각 모델별 입력 행렬(n_samples, n_features) dict
        y:          실제 타깃 배열 shape=(n_samples,)
        cv:         KFold 혹은 PredefinedSplit 등 cross_val_predict에 넘길 CV 객체
        save_prefix:파일명 접두사 (default="oof"),
                    결과는 "oof_ridge_oof.npy", "oof_rf_oof.npy" 등으로 저장

    Returns:
        oof_preds:  {'ridge': preds_ridge_oof, 'rf': preds_rf_oof, 'xgb': preds_xgb_oof}
    """
    oof_preds = {}
    for name, model in models.items():
        X = X_dict[name]
        preds = cross_val_predict(
            model, X, y,
            cv=cv, method="predict", n_jobs=-1
        )
        oof_preds[name] = preds
        # 파일로도 저장
        np.save(f"{save_prefix}_{name}_oof.npy", preds)
    # y도 함께 저장
    np.save(f"{save_prefix}_y_train.npy", y)
    return oof_preds