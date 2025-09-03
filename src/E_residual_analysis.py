import numpy as np
import os

# 영향치 분석 함수
import statsmodels.api as sm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # 필요 시 사용
from IPython.core.display_functions import display
from scipy.stats import shapiro
from sklearn.inspection import PartialDependenceDisplay
import matplotlib.font_manager as fm
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson


def residual_analysis(full_df: pd.DataFrame, best_model):
    # 1) 2023년 홀드-out 데이터와 예측값 불러오기
    test_df  = full_df[full_df['year'] == 2023].copy()
    features = ['temp_mean','humid_mean','ws_ins_max','rn_day',
                'is_weekend','month_sin','month_cos','is_holiday']
    X_test   = test_df[features]
    y_test   = test_df['call_count'].values
    preds    = best_model.predict(X_test)

    # 2) 잔차(residuals) 계산
    test_df['preds']     = preds
    test_df['residual']  = test_df['call_count'] - test_df['preds']
    test_df['abs_resid'] = test_df['residual'].abs()

    # 3) 잔차 기본 통계
    print("Residual mean:   ", test_df['residual'].mean())
    print("Residual median: ", test_df['residual'].median())
    print("Residual std:    ", test_df['residual'].std())
    print("Residual IQR:    ", test_df['abs_resid'].quantile(0.75) - test_df['abs_resid'].quantile(0.25))

    # 4) 잔차 분포 히스토그램
    plt.figure(figsize=(6,4))
    plt.hist(test_df['residual'], bins=30, edgecolor='k')
    plt.axvline(0, color='r', linestyle='--')
    plt.title("Residual Distribution (2023)")
    plt.xlabel("Residual (y_true - y_pred)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

    # 5) Predicted vs Residual 산점도
    plt.figure(figsize=(6,4))
    plt.scatter(test_df['preds'], test_df['residual'], alpha=0.5)
    plt.hlines(0, test_df['preds'].min(), test_df['preds'].max(), colors='r', linestyles='--')
    plt.title("Predicted vs Residual (2023)")
    plt.xlabel("Predicted call_count")
    plt.ylabel("Residual")
    plt.tight_layout()
    plt.show()

    # 6) 요일별 평균 절대잔차
    plt.figure(figsize=(6,4))
    sns.barplot(data=test_df, x='weekday', y='abs_resid')
    plt.title("Weekday vs Mean Absolute Residual")
    plt.xlabel("Weekday (0=Mon)")
    plt.ylabel("Mean |Residual|")
    plt.tight_layout()
    plt.show()

    # 7) 월별 평균 절대잔차
    plt.figure(figsize=(6,4))
    sns.barplot(data=test_df, x='month', y='abs_resid')
    plt.title("Month vs Mean Absolute Residual")
    plt.xlabel("Month")
    plt.ylabel("Mean |Residual|")
    plt.tight_layout()
    plt.show()

    # 8) 구별 × 월별 오차 히트맵
    pivot = test_df.pivot_table(index='address_gu',
                                columns='month',
                                values='abs_resid',
                                aggfunc='mean')
    plt.figure(figsize=(10,6))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis")
    plt.title("구 × Month Mean Absolute Residual")
    plt.xlabel("Month")
    plt.ylabel("address_gu")
    plt.tight_layout()
    plt.show()

    # 9) 상위 10개 오차 케이스
    worst10 = test_df.nlargest(10, 'abs_resid')
    print(worst10[['tm','address_gu','sub_address','call_count','preds','residual']])


def residual_analysis_advanced(
    full_df: pd.DataFrame,
    model,
    year: int = 2023,
    features: list = None,
    out_dir: str = "residual_plots",
    plot_options: dict = None
) -> dict:
    """
    Enhanced residual analysis supporting sklearn Pipelines and Keras models,
    feature-specific plots, and structured return values.

    Returns dict with keys: 'df', 'stats', 'percentiles', 'worst10'.
    """
    # Ensure Korean font for plots (맑은 고딕)
    font_path = "C:/Windows/Fonts/malgun.ttf"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        plt.rcParams['font.family'] = 'Malgun Gothic'
        plt.rcParams['axes.unicode_minus'] = False

    # 1) Default options
    opts = {"hist":True, "pred_scatter":True,
            "feature_scatter":True, "heatmaps":True, "pdp":True}
    if plot_options:
        opts.update(plot_options)

    # 2) Ensure year column
    df = full_df.copy()
    if 'year' not in df.columns:
        df['year'] = df['tm'].dt.year

    # 3) Prepare test subset
    test_df = df[df['year']==year].copy()
    X_test = test_df[features]
    y_test = test_df['call_count'].values

    # 4) Predict
    if hasattr(model, 'input_shape'):
        # Keras model expects 4D
        arr = X_test.values
        inp = model.input_shape
        if len(inp)==4:
            _,h,w,c = inp
            arr = arr.reshape((-1,h,w,c))
        preds = model.predict(arr).flatten()
    else:
        # sklearn Pipeline: align features to those used in fitting
        try:
            # pipeline case: use pipeline.feature_names_in_
            expected = getattr(model, 'feature_names_in_', None)
            if expected is None and hasattr(model, 'named_steps'):
                # pick scaler or model step
                if 'scaler' in model.named_steps:
                    expected = model.named_steps['scaler'].feature_names_in_
                else:
                    expected = model.named_steps['model'].feature_names_in_
            X_for_pred = X_test.loc[:, expected]
        except Exception:
            X_for_pred = X_test
        preds = model.predict(X_for_pred)

    test_df['preds'] = preds
    test_df['residual'] = test_df['call_count'] - test_df['preds']
    test_df['abs_resid'] = test_df['residual'].abs()

    # 5) Compute statistics
    stats = {k:test_df['residual'].agg(func) for k,func in [
        ('mean', 'mean'), ('median','median'), ('std','std')]
    }
    stats['IQR'] = test_df['abs_resid'].quantile(0.75) - test_df['abs_resid'].quantile(0.25)
    pct = {f"{int(q*100)}%": test_df['residual'].quantile(q)
           for q in [0.1,0.25,0.5,0.75,0.9]}

    # 6) Histogram
    if opts["hist"]:
        plt.figure(figsize=(6,4))
        sns.histplot(test_df['residual'], bins=30, edgecolor='k')
        plt.axvline(0,color='r',linestyle='--')
        plt.title(f"Residual Distribution ({year})")
        plt.tight_layout(); plt.savefig(f"{out_dir}/hist_{year}.png",dpi=150); plt.close()

    # 7) Pred vs Residual
    if opts["pred_scatter"]:
        plt.figure(figsize=(6,4))
        plt.scatter(test_df['preds'], test_df['residual'], alpha=0.5,s=10)
        plt.hlines(0, min(test_df['preds']), max(test_df['preds']), colors='r',linestyles='--')
        plt.title(f"Pred vs Residual ({year})")
        plt.tight_layout(); plt.savefig(f"{out_dir}/pred_scatter_{year}.png",dpi=150); plt.close()

    # 8) Feature vs Residual
    if opts["feature_scatter"]:
        for feat in features:
            if np.issubdtype(test_df[feat].dtype, np.number):
                plt.figure(figsize=(5,3))
                sns.scatterplot(x=test_df[feat], y=test_df['residual'], s=8, alpha=0.4)
                plt.axhline(0, color='r', linestyle='--')
                plt.title(f"Residual vs {feat}")
                plt.tight_layout(); plt.savefig(f"{out_dir}/resid_vs_{feat}_{year}.png",dpi=150); plt.close()

    # 9) Heatmaps
    if opts["heatmaps"]:
        for idx,col in [('address_gu','Gu'),('weekday','Weekday')]:
            pivot = test_df.pivot_table(index=idx, columns='month', values='abs_resid', aggfunc='mean')
            plt.figure(figsize=(8,5))
            sns.heatmap(pivot,annot=True,fmt=".2f",cmap="viridis")
            plt.title(f"{col}×Month |Residual| ({year})")
            plt.tight_layout(); plt.savefig(f"{out_dir}/heat_{idx}_{year}.png",dpi=150); plt.close()

    # 10) Top 10 worst
    worst10 = test_df.nlargest(10,'abs_resid')

    # 11) PDP for sklearn
    if opts['pdp'] and not hasattr(model,'input_shape'):
        try:
            disp = PartialDependenceDisplay.from_estimator(model, X_test, features[:2], kind='average', grid_resolution=20)
            plt.tight_layout(); plt.savefig(f"{out_dir}/pdp_{year}.png",dpi=150); plt.close()
        except Exception:
            pass

    return {
        'df': test_df,
        'stats': stats,
        'percentiles': pct,
        'worst10': worst10
    }


def diagnose_residuals(test_df, features, year, out_dir="diag_residuals"):
    """
    1) QQ-plot 및 Shapiro-Wilk 정규성 검정
    2) Breusch-Pagan 이분산성 검정
    3) Durbin-Watson 자기상관 검정 및 ACF 플롯
    """
    os.makedirs(out_dir, exist_ok=True)
    df = test_df.copy()

    # 1. QQ-plot (정규성 시각화)
    plt.figure(figsize=(6,6))
    sm.qqplot(df['residual'], line='45', fit=True)
    plt.title(f"QQ-Plot of Residuals ({year})")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/qqplot_{year}.png", dpi=150)
    plt.close()

    # 2. Shapiro-Wilk 정규성 검정
    stat, p = shapiro(df['residual'])
    print(f"[Shapiro-Wilk] stat={stat:.4f}, p-value={p:.4f}")

    # 3. Breusch-Pagan 이분산성 검정
    lm_stat, lm_p, f_stat, f_p = het_breuschpagan(
        df['residual'],
        sm.add_constant(df[features])
    )
    print(f"[Breusch-Pagan] LM p-value={lm_p:.4f}, F p-value={f_p:.4f}")

    # 4. Durbin-Watson 검사 (1~4 범위, 2에 가까울수록 자기상관 없음)
    dw = durbin_watson(df['residual'])
    print(f"[Durbin-Watson] stat={dw:.4f}")

    # 5. ACF 플롯
    plt.figure(figsize=(6,4))
    plot_acf(df['residual'], lags=30)
    plt.title(f"ACF of Residuals ({year})")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/resid_acf_{year}.png", dpi=150)
    plt.close()



def influence_analysis(
    test_df: pd.DataFrame,
    features: list,
    year: int,
    out_dir: str = "influence"
):
    """
    1) OLS 회귀모델 적합 (잔차 분리 위해)
    2) Cook's distance 플롯 및 상위 영향치 추출
    """
    os.makedirs(out_dir, exist_ok=True)
    df = test_df.copy()

    # 0) X_df: 오직 숫자형으로 강제 변환
    X_df = df[features].apply(pd.to_numeric, errors='coerce').fillna(0)
    #  상수항 추가
    X_const = sm.add_constant(X_df)

    # → numpy array 로 변환 (float32/float64)
    X_mat = X_const.to_numpy(dtype=float)

    # y 역시 float array
    y_vec = pd.to_numeric(df['call_count'], errors='coerce').fillna(0).to_numpy(dtype=float)

    # 1) OLS 모델 적합
    model = sm.OLS(y_vec, X_mat).fit()
    influence = model.get_influence()

    # 2) Cook's distance
    cooks_d = influence.cooks_distance[0]
    plt.figure(figsize=(6,4))
    plt.stem(np.arange(len(cooks_d)), cooks_d, markerfmt=",")
    plt.title(f"Cook's Distance ({year})")
    plt.xlabel("Index")
    plt.ylabel("Cook's D")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/cooks_distance_{year}.png", dpi=150)
    plt.close()

    # 3) 영향치 상위 10개
    idx = np.argsort(cooks_d)[-10:][::-1]
    worst = df.iloc[idx].copy()
    worst['cooks_d'] = cooks_d[idx]
    print("Top 10 influential points:")
    display(worst[['tm','address_gu','sub_address','call_count','preds','residual','cooks_d']])

# 그룹별 잔차 비교 함수
def group_residual_summary(test_df, year, group_cols, out_dir="group_resid"):
    """
    group_cols 리스트에 따라 그룹별 평균, 표준편차, IQR 계산 및 출력
    예: group_cols=['address_gu'], 또는 ['address_gu','weekday']
    """
    os.makedirs(out_dir, exist_ok=True)
    df = test_df.copy()
    grp = df.groupby(group_cols)['residual']

    summary = grp.agg(['mean','std', lambda x: np.subtract(*np.percentile(x, [75,25]))])
    summary.columns = ['mean_resid','std_resid','IQR_resid']
    summary.to_csv(f"{out_dir}/summary_{year}_{'_'.join(group_cols)}.csv")

    print(f"Group residual summary by {group_cols}:")
    display(summary.head(10))

