import folium
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error


def compare_predictions(
        df_2023: pd.DataFrame,
        model_holdout, model_retrained,
        features: list,
        out_path: str = "results/pred_comparison_2023.png"
):
    """
    두 모델의 2023년 예측 결과 분포 및 RMSE 비교 시각화
    """

    plt.rc('font', family='Malgun Gothic')
    plt.rcParams['axes.unicode_minus'] = False  # 마이너스 깨짐 방지

    X_2023 = df_2023[features]
    y_2023 = df_2023["call_count"].values

    # 예측
    preds_hold = model_holdout.predict(X_2023)
    preds_retr = model_retrained.predict(X_2023)

    # RMSE 계산
    rmse_hold = np.sqrt(mean_squared_error(y_2023, preds_hold))
    rmse_retr = np.sqrt(mean_squared_error(y_2023, preds_retr))

    # 📊 시각화
    plt.figure(figsize=(8, 5))
    sns.kdeplot(preds_hold, label=f"Holdout 예측 (RMSE={rmse_hold:.3f})", linestyle="--", color='blue')
    sns.kdeplot(preds_retr, label=f"Retrained 예측 (RMSE={rmse_retr:.3f})", color='green')
    sns.kdeplot(y_2023, label="실제값", color='black')

    plt.title("2023년 예측 분포 비교")
    plt.xlabel("예측된 call_count")
    plt.ylabel("밀도 (Density)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.show()


def visualize(df):
    # 2. 구별 + 카테고리별 평균 신고 건수 계산
    category_cols = ['구급', '구조', '화재', '기타']
    gu_cat_avg = df.groupby('address_gu')[category_cols].mean()

    # 3. 한글 폰트 설정 (Windows 기준)
    plt.rc('font', family='Malgun Gothic')
    plt.rcParams['axes.unicode_minus'] = False  # 마이너스 깨짐 방지

    # 4. stacked bar plot
    ax = gu_cat_avg.plot(kind='bar', stacked=True, figsize=(12, 7), colormap='tab20')
    plt.title('구별 + 카테고리별 평균 119 신고 건수')
    plt.xlabel('부산광역시 구 단위')
    plt.ylabel('평균 신고 건수')
    plt.xticks(rotation=45)
    plt.legend(title='신고 카테고리', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.show()

    stn_cat_avg = df.groupby('stn')[category_cols].mean()


    ax = stn_cat_avg.plot(kind='bar', stacked=True, figsize=(12, 7), colormap='tab20')
    plt.title('기상관측소(stn)별 + 카테고리별 평균 119 신고 건수')
    plt.xlabel('기상관측소 코드 (stn)')
    plt.ylabel('평균 신고 건수')
    plt.xticks(rotation=45)
    plt.legend(title='신고 카테고리', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.show()

    stn_coords = {
        159: {'lat': 35.1047, 'lon': 129.0306},
        904: {'lat': 35.2103, 'lon': 128.9745},
        910: {'lat': 35.2442, 'lon': 129.2153},
        921: {'lat': 35.1368, 'lon': 129.0844},
        923: {'lat': 35.1292, 'lon': 129.0461},
        937: {'lat': 35.1972, 'lon': 129.0108},
        938: {'lat': 35.1627, 'lon': 128.9831},
        939: {'lat': 35.0972, 'lon': 128.9747},
        940: {'lat': 35.0977, 'lon': 129.0208},
        941: {'lat': 35.1456, 'lon': 129.1142},
        942: {'lat': 35.1733, 'lon': 129.0817},
        950: {'lat': 35.1631, 'lon': 129.1636}
    }

    # stn별 address_gu 목록 추출 (중복 제거)
    stn_gu_map = (
        df[['stn', 'address_gu']]
        .drop_duplicates()
        .groupby('stn')['address_gu']
        .apply(list)
        .to_dict()
    )

    # 지도 초기화 (부산 중심)
    m = folium.Map(location=[35.1796, 129.0756], zoom_start=11)

    print(df['stn'].unique())
    #  stn마다 CircleMarker 추가
    stn_call_sum = df.groupby('stn')['call_count'].sum().reset_index()
    for _, row in stn_call_sum.iterrows():
        stn = row['stn']
        total_calls = row['call_count']
        if stn in stn_coords:
            lat = stn_coords[stn]['lat']
            lon = stn_coords[stn]['lon']
            gu_list = stn_gu_map.get(stn, [])
            popup_text = f"""
            <b>stn:</b> {stn}<br>
            <b>총 신고 건수:</b> {int(total_calls)}건<br>
            <b>관할 구:</b> {', '.join(gu_list)}
            """
            folium.CircleMarker(
                location=(lat, lon),
                radius=5 + total_calls / 500,  # 신고량 따라 크기 조절
                color='crimson',
                fill=True,
                fill_opacity=0.7,
                popup=folium.Popup(popup_text, max_width=300)
            ).add_to(m)

    # ✅ 7. 지도 저장
    m.save("stn_call_map.html")
    print("✅ stn_call_map.html 생성 완료. 브라우저에서 열어보세요!")

def compare_models_2024(preds_holdout, preds_retrained, meta_df):
    sns.kdeplot(preds_holdout, label='Holdout 예측', linestyle='--', color='blue')
    sns.kdeplot(preds_retrained, label='Retrained 예측', color='green')
    plt.title("2024년 모델별 예측 분포 비교")
    plt.xlabel("예측된 call_count")
    plt.ylabel("밀도 (Density)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    diff = np.abs(preds_holdout - preds_retrained)

    sns.histplot(diff, bins=20, kde=True)
    plt.title("두 모델 간 예측값 차이 분포")
    plt.xlabel("예측값 차이 (절댓값)")
    plt.ylabel("빈도")
    plt.tight_layout()
    plt.show()

    meta_df['diff'] = diff
    sns.boxplot(x='address_gu', y='diff', data=meta_df)
    plt.xticks(rotation=45)
    plt.title("구별 예측값 차이 (Holdout vs Retrained)")

def plot_feature_importance(model_bundle, top_n=20, title='Top Features'):
    """
    Random Forest 또는 Tree 기반 모델의 feature importance를 시각화합니다.

    Args:
        model_bundle (dict): {'model': 학습된 모델 객체, 'features': 피처 이름 리스트}
        top_n (int): 상위 몇 개 피처를 시각화할지 (기본: 20)
        title (str): 그래프 제목

    Returns:
        None (시각화 출력)
    """
    model = model_bundle['model']
    feature_names = model_bundle['features']

    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)

    plt.figure(figsize=(10, 8))
    plt.barh(importance_df['feature'][:top_n][::-1], importance_df['importance'][:top_n][::-1])
    plt.xlabel("Feature Importance")
    plt.title(title)
    plt.tight_layout()
    plt.show()
