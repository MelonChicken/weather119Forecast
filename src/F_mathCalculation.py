import numpy as np
import pandas as pd

from sklearn.linear_model import LassoCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def impute_median(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = df.select_dtypes(include="number").columns
    # 열별 중앙값 계산
    medians = df[num_cols].median()
    # 한 번에 채우고 바로 대입
    df[num_cols] = df[num_cols].fillna(medians)
    return df


def vif_filter(df: pd.DataFrame, base_feats: list,
               thresh: float = 10.0, verbose=True) -> list:
    """
    VIF가 thresh 이상인 변수를 순차적으로 제거.
    반환 : 남겨둘 feature 리스트
    """
    X = df[base_feats].copy()
    keep = base_feats.copy()

    while True:
        vif = pd.Series(
            [variance_inflation_factor(X[keep].values, i)
             for i in range(len(keep))],
            index=keep,
            name='VIF'
        )
        max_vif = vif.max()
        if max_vif < thresh:  # 전부 허용수준 이하
            break
        drop_feat = vif.idxmax()
        keep.remove(drop_feat)
        if verbose:
            print(f"⚠️ {drop_feat} 제거 (VIF={max_vif:.1f})")
    return keep


def lasso_select(df: pd.DataFrame, feats: list, y_col='call_count',
                 alpha_grid=np.logspace(-3, 1, 30)) -> list:
    X, y = df[feats], df[y_col]
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('lasso',  LassoCV(cv=5, alphas=alpha_grid, random_state=42))
    ]).fit(X, y)

    # 0이 아닌 계수만 남김
    coef = pipe.named_steps['lasso'].coef_
    selected = [f for f,c in zip(feats, coef) if c != 0]
    print(f"💡 Lasso가 선택한 {len(selected)}개 변수 :", selected)
    return selected

