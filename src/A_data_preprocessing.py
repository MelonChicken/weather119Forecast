import os
import pickle
import pandas as pd
import holidays
from math import radians, sin, cos, sqrt, atan2
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from F_mathCalculation import *

def smart_read_csv(path, encodings=('euc-kr', 'utf-8', 'cp949', 'latin1')):
    """
    여러 인코딩을 차례로 시도해서 성공하는 첫 번째 인코딩으로
    pandas.read_csv 를 호출합니다.
    """
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"✔️  Loaded '{path}' using encoding={enc}")
            return df
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(f"None of {encodings} worked for {path}")

def rf_data_preprocessing(call119_df: pd.DataFrame, cat119_df: pd.DataFrame) -> pd.DataFrame:
    import pandas as pd
    import numpy as np

    # 1. 컬럼명 정리
    call119_df.columns = [col.replace('call119_train.', '') for col in call119_df.columns]
    cat119_df.columns = [col.replace('cat119_train.', '') for col in cat119_df.columns]
    call119_df.columns = [col.lower() for col in call119_df.columns]
    cat119_df.columns = [col.lower() for col in cat119_df.columns]

    # 2. 결측치 처리
    call119_df.replace(-99.0, np.nan, inplace=True)
    call119_df = call119_df.fillna(call119_df.median(numeric_only=True))

    # 3. 주요 열 및 파생 변수
    cols = ['stn', 'tm', 'address_city', 'address_gu', 'sub_address',
            'ws_ins_max', 'ws_max', 'rn_day',
            'hm_max', 'hm_min', 'ta_max', 'ta_min', 'call_count']
    cols = [col for col in cols if col in call119_df.columns]  # 테스트셋은 call_count 없음
    df = call119_df[cols].copy()

    df['temp_mean'] = (df['ta_max'] + df['ta_min']) / 2
    df['temp_range'] = df['ta_max'] - df['ta_min']
    df['humid_mean'] = (df['hm_max'] + df['hm_min']) / 2
    df['hm_range'] = df['hm_max'] - df['hm_min']
    df['wind_range'] = df['ws_max'] - df['ws_ins_max']
    df.drop(columns=['ta_max', 'ta_min', 'hm_max', 'hm_min', 'ws_max'], inplace=True)

    # 4. 신고유형 피벗 (call_count가 없을 경우 .size()로 대체)
    if 'call_count' in cat119_df.columns:
        cat_piv = (
            cat119_df
            .groupby(['tm', 'address_city', 'address_gu', 'sub_address', 'cat'], as_index=False)
            ['call_count'].sum()
            .pivot(index=['tm','address_city','address_gu','sub_address'], columns='cat', values='call_count')
            .reset_index()
        )
    else:
        cat_piv = (
            cat119_df
            .groupby(['tm', 'address_city', 'address_gu', 'sub_address', 'cat'], as_index=False)
            .size()
            .pivot(index=['tm','address_city','address_gu','sub_address'], columns='cat', values='size')
            .reset_index()
        )

    cat_piv.fillna(0, inplace=True)
    cat_piv.columns = ['tm','address_city','address_gu','sub_address'] + [f'cat_{c}' for c in cat_piv.columns[4:]]
    df = df.merge(cat_piv, how='left', on=['tm','address_city','address_gu','sub_address'])

    for c in ['cat_구급', 'cat_구조', 'cat_기타', 'cat_화재']:
        df[c] = df.get(c, 0)

    # 5. 날짜 파생 변수
    df['tm'] = pd.to_datetime(df['tm'], format='%Y%m%d')
    df['weekday']    = df['tm'].dt.dayofweek
    df['is_weekend'] = df['weekday'].isin([5,6]).astype(int)
    df['month']      = df['tm'].dt.month
    df['month_sin']  = np.sin(2*np.pi*df['month']/12)
    df['month_cos']  = np.cos(2*np.pi*df['month']/12)
    df['is_holiday'] = 0  # 공휴일은 미포함

    # 6. 변화량 및 요일 OHE
    df.sort_values(['address_city','address_gu','sub_address','tm'], inplace=True)
    df['delta_temp'] = df.groupby(['address_city','address_gu','sub_address'])['temp_mean'].diff().fillna(0)
    df['delta_rain'] = df.groupby(['address_city','address_gu','sub_address'])['rn_day'].diff().fillna(0)
    df['has_rain'] = (df['rn_day'] > 0).astype(int)

    weekday_ohe = pd.get_dummies(df['weekday'], prefix='weekday')
    df = pd.concat([df, weekday_ohe], axis=1)

    df['stn'] = df['stn'].astype('category')

    return df

# ─────────────────────────────────────────────────────────────────────────────
# Enhanced Data Preprocessing for 119 Call & Category Data
# ─────────────────────────────────────────────────────────────────────────────
def train_data_preprocessing(call119_df: pd.DataFrame, cat119_df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess raw 119 call data and category data into a feature-rich DataFrame.

    Steps:
      1) Clean column names
      2) Handle missing values (-99 -> median imputation)
      3) Generate weather and target features
      4) Pivot and merge categorical counts
      5) Create date-based features
      6) Introduce non-linear, lagging, and seasonal features
      7) Ensure monthly dummy consistency

    Returns:
      DataFrame with processed features and original call_count target.
    """
    # --------------------------------------------------------------------------
    # 1. 열 이름 표준화
    # Remove file-prefixes and convert to lower-case for consistency
    call119_df.columns = [col.replace('call119_train.', '') for col in call119_df.columns]
    cat119_df.columns  = [col.replace('cat119_train.', '')  for col in cat119_df.columns]
    call119_df.columns = [col.lower() for col in call119_df.columns]
    cat119_df.columns  = [col.lower() for col in cat119_df.columns]

    # --------------------------------------------------------------------------
    # 2. 결측치 처리
    # In dataset, -99.0 denotes missing; replace with NaN then fill by near stn values
    call119_df.replace(-99.0, np.nan, inplace=True)
    # call119_df = fill_missing_by_nearest_station_simple(call119_df)
    call119_df = impute_median(call119_df)

    # --------------------------------------------------------------------------
    # 3. 핵심 피처 추출 및 생성
    cols = [
        'stn', 'tm', 'address_city', 'address_gu', 'sub_address',
        'ws_ins_max', 'rn_day',      # Max wind speed & daily rainfall
        'hm_max', 'hm_min',          # Max/min humidity
        'ta_max', 'ta_min',          # Max/min temperature
        'call_count'                 # Target variable
    ]
    df = call119_df[cols].copy()

    # Temperature: mean and range capture central tendency and variability
    df['temp_mean']  = (df['ta_max'] + df['ta_min']) / 2
    df['temp_range'] = df['ta_max'] - df['ta_min']

    # Humidity: average of max/min
    df['humid_mean'] = (df['hm_max'] + df['hm_min']) / 2

    # Drop raw humidity/temperature extremes once aggregated
    df.drop(columns=['ta_max', 'ta_min', 'hm_max', 'hm_min'], inplace=True)

    # --------------------------------------------------------------------------
    # 4. 범주별 신고 건수 피벗 병합
    # cat119_df: columns [tm, address_city, address_gu, sub_address, cat, call_count]
    # Group by location/time/cat then pivot into separate columns per cat
    cat_piv = (
        cat119_df
        .groupby(['tm', 'address_city', 'address_gu', 'sub_address', 'cat'], as_index=False)
        ['call_count'].sum()
        .pivot(
            index=['tm','address_city','address_gu','sub_address'],
            columns='cat', values='call_count'
        )
        .reset_index()
    )
    # Replace NaN with 0 (no events of that category)
    cat_piv.fillna(0, inplace=True)
    # Rename pivot columns to 'cat_구급', 'cat_구조', etc.
    cat_piv.columns = [
        'tm','address_city','address_gu','sub_address'
    ] + [f'cat_{c}' for c in cat_piv.columns[4:]]

    # Merge back into main df on tm + location
    df = df.merge(
        cat_piv,
        how='left',
        on=['tm','address_city','address_gu','sub_address']
    )
    # Ensure all four categories exist even if zero
    for c in ['cat_구급','cat_구조','cat_기타','cat_화재']:
        df[c] = df.get(c, 0)

    # --------------------------------------------------------------------------
    # 5. 날짜 관련 파생 변수
    # Convert tm to datetime and extract calendar components
    df['tm'] = pd.to_datetime(df['tm'], format='%Y%m%d')
    df['weekday']    = df['tm'].dt.dayofweek                   # 0=Mon, 6=Sun
    df['is_weekend'] = df['weekday'].isin([5,6]).astype(int)
    df['month']      = df['tm'].dt.month
    # Circular encoding for month
    df['month_sin']  = np.sin(2*np.pi*df['month']/12)
    df['month_cos']  = np.cos(2*np.pi*df['month']/12)

    # Korean public holidays lookup
    years = df['tm'].dt.year.unique().tolist()
    kr_hols = holidays.KR(years=years)
    df['is_holiday'] = df['tm'].dt.date.isin(kr_hols.keys()).astype(int)

    # --------------------------------------------------------------------------
    # 6. 비선형 및 누적 피처
    # Non-linear temperature effect (quadratic)
    df['temp_mean_sq'] = df['temp_mean'] ** 2
    # Log-transformed rainfall to dampen extreme values
    df['rn_day_log']   = np.log1p(df['rn_day'])

    # Rolling sum of rainfall over past 3 and 7 days per sub_address
    df.sort_values(['address_city','address_gu','sub_address','tm'], inplace=True)
    df['rain_3d_sum'] = (
        df.groupby(['address_city','address_gu','sub_address'])['rn_day']
          .transform(lambda s: s.rolling(3, min_periods=1).sum())
    )
    df['rain_7d_sum'] = (
        df.groupby(['address_city','address_gu','sub_address'])['rn_day']
          .transform(lambda s: s.rolling(7, min_periods=1).sum())
    )

    # --------------------------------------------------------------------------
    # 7. 특보·계절 플래그
    df['is_summer']     = df['month'].isin([7,8]).astype(int)
    df['is_heatwave']   = (df['temp_mean'] >= 33).astype(int)
    df['is_heavy_rain'] = (df['rn_day']   >= 30).astype(int)

    # --------------------------------------------------------------------------
    # 8. 과거 신고량 라그(Lag) 피처
    df['lag1_call'] = (
        df.groupby(['address_city','address_gu','sub_address'])['call_count']
          .shift(1).fillna(0)
    )
    df['lag7_call'] = (
        df.groupby(['address_city','address_gu','sub_address'])['call_count']
          .shift(7).fillna(0)
    )

    # --------------------------------------------------------------------------
    # 9. 연중일(cycle) 사인·코사인
    df['doy']     = df['tm'].dt.dayofyear
    df['doy_sin'] = np.sin(2*np.pi*df['doy']/365)
    df['doy_cos'] = np.cos(2*np.pi*df['doy']/365)

    # --------------------------------------------------------------------------
    # 10. 월별 더미 변수 (1~12월 모두 포함)
    month_dummies = pd.get_dummies(df['month'], prefix='month')
    for m in range(1,13):
        col = f'month_{m}'
        if col not in month_dummies:
            month_dummies[col] = 0
    # Reorder columns month_1...month_12
    month_dummies = month_dummies[[f'month_{m}' for m in range(1,13)]]
    df = pd.concat([df, month_dummies], axis=1)


    return df



def test_data_preprocessing(
        call119_df: pd.DataFrame,
        cat119_df:  pd.DataFrame
) -> pd.DataFrame:
    """
    Preprocess raw test 119 call data and category data into features.

    Steps:
      1) Clean column names
      2) Handle missing values (-99 -> median imputation)
      3) Generate weather-based features
      4) Pivot and merge categorical counts
      5) Create date-based features
      6) Introduce non-linear & seasonal features
      7) Prepare month dummies (1~12)

    Returns:
      DataFrame with same feature columns as training (except lag-call_count).
    """
    # --------------------------------------------------------------------------
    # 1. 컬럼명 정리
    # Remove test file prefixes and lowercase for uniformity
    call119_df.columns = [c.replace('test_call119.', '') for c in call119_df.columns]
    call119_df.columns = [c.lower() for c in call119_df.columns]
    cat119_df.columns  = [c.replace('test_cat119.', '') for c in cat119_df.columns]
    cat119_df.columns  = [c.lower() for c in cat119_df.columns]

    # --------------------------------------------------------------------------
    # 2. 결측치 처리
    # -99 indicates missing; convert to NaN then impute median
    call119_df.replace(-99.0, np.nan, inplace=True)
    # call119_df = fill_missing_by_nearest_station_simple(call119_df)
    call119_df = impute_median(call119_df)

    # --------------------------------------------------------------------------
    # 3. 주요 열 선택 및 파생 변수 생성
    # call_count absent => exclude from df
    keep = [
        'stn', 'tm', 'address_city', 'address_gu', 'sub_address',
        'ws_ins_max', 'rn_day',      # maximum instantaneous wind speed, daily rain
        'hm_max', 'hm_min',          # humidity extremes
        'ta_max', 'ta_min'           # temperature extremes
    ]
    df = call119_df[keep].copy()

    # Temperature: mean and range
    df['temp_mean']  = (df['ta_max'] + df['ta_min']) / 2
    df['temp_range'] = df['ta_max'] - df['ta_min']

    # Humidity: average of max/min
    df['humid_mean'] = (df['hm_max'] + df['hm_min']) / 2

    # Remove raw extremes columns
    df.drop(columns=['ta_max','ta_min','hm_max','hm_min'], inplace=True)

    # --------------------------------------------------------------------------
    # 4. 카테고리별 신고 건수 피벗 병합
    # Use groupby.size() since call_count not present
    cat_piv = (
        cat119_df
        .groupby(['tm','address_city','address_gu','sub_address','cat'], as_index=False)
        .size()
        .pivot(
            index=['tm','address_city','address_gu','sub_address'],
            columns='cat', values='size'
        )
        .reset_index()
    )
    # Rename columns to 'cat_구급', etc.
    cat_cols = [f"cat_{c}" for c in cat_piv.columns[4:]]
    cat_piv.columns = ['tm','address_city','address_gu','sub_address'] + cat_cols
    cat_piv.fillna(0, inplace=True)

    # Merge pivoted category counts
    df = df.merge(
        cat_piv,
        how='left',
        on=['tm','address_city','address_gu','sub_address']
    )
    # Ensure each category exists
    for c in cat_cols:
        df[c] = df[c].fillna(0)

    # --------------------------------------------------------------------------
    # 5. 날짜 파생 변수 생성
    df['tm'] = pd.to_datetime(df['tm'], format='%Y%m%d')
    df['weekday']    = df['tm'].dt.dayofweek
    df['is_weekend'] = df['weekday'].isin([5,6]).astype(int)
    df['month']      = df['tm'].dt.month
    df['month_sin']  = np.sin(2*np.pi*df['month']/12)
    df['month_cos']  = np.cos(2*np.pi*df['month']/12)

    # Public holiday flag
    years = df['tm'].dt.year.unique().tolist()
    kr_hols = holidays.KR(years=years)
    df['is_holiday'] = df['tm'].dt.date.isin(kr_hols.keys()).astype(int)

    # --------------------------------------------------------------------------
    # 6. 추가 파생: 비선형 및 계절 플래그
    # Quadratic temperature and log rainfall (same as train)
    df['temp_mean_sq'] = df['temp_mean'] ** 2
    df['rn_day_log']   = np.log1p(df['rn_day'])
    # Seasonal flags
    df['is_summer']     = df['month'].isin([7,8]).astype(int)
    df['is_heatwave']   = (df['temp_mean'] >= 33).astype(int)
    df['is_heavy_rain'] = (df['rn_day']   >= 30).astype(int)

    # --------------------------------------------------------------------------
    # 7. 시간 주기성: day-of-year sine/cosine
    df['doy']     = df['tm'].dt.dayofyear
    df['doy_sin'] = np.sin(2*np.pi*df['doy']/365)
    df['doy_cos'] = np.cos(2*np.pi*df['doy']/365)

    # --------------------------------------------------------------------------
    # 8. 월별 더미 (ensure 1~12)
    month_dummies = pd.get_dummies(df['month'], prefix='month')
    for m in range(1,13):
        col = f'month_{m}'
        if col not in month_dummies:
            month_dummies[col] = 0
    month_dummies = month_dummies[[f'month_{m}' for m in range(1,13)]]
    df = pd.concat([df, month_dummies], axis=1)

    return df


def VIF_evaluate(call119_df: pd.DataFrame, cat119_df: pd.DataFrame):

    # #1. 열 이름 정리 (접두어 제거)
    # call119_df.columns = [col.replace('call119_train.', '') for col in call119_df.columns]
    #
    # # 2. 결측치 처리
    # call119_df.replace(-99.0, np.nan, inplace=True)
    # fill_missing_by_nearest_station_simple(call119_df)

    full_df = train_data_preprocessing(call119_df, cat119_df)
    # 1. 수치형 변수만 선택 (call_count 제외)
    X_vif = full_df.select_dtypes(include=[np.number]).drop(columns=['call_count'])

    # 2. 상수항 추가 (필수)
    X_vif_const = add_constant(X_vif)

    # 3. VIF 계산
    vif_data = pd.DataFrame()
    vif_data['feature'] = X_vif_const.columns
    vif_data['VIF'] = [variance_inflation_factor(X_vif_const.values, i) for i in range(X_vif_const.shape[1])]

    # 4. 결과 정렬
    print(vif_data.sort_values(by='VIF', ascending=False))

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # km 단위
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

def fill_missing_by_nearest_station_simple(df):
    df_filled = df.copy()

    # 내부에서 stn 좌표 정의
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

    weather_cols = [
        'ta_max', 'ta_min', 'ta_max_min',
        'hm_min', 'hm_max',
        'ws_max', 'ws_ins_max',
        'rn_day'
    ]

    fill_count = 0
    fill_stat = {col: 0 for col in weather_cols}
    example_log = None

    for idx, row in df.iterrows():
        tm = row['tm']
        stn = row['stn']
        if stn not in stn_coords:
            continue

        missing_cols = [col for col in weather_cols if pd.isna(row[col])]
        if not missing_cols:
            continue

        # 동일한 날짜 중 결측치 없는 후보 관측소
        candidates = df[
            (df['tm'] == tm) &
            (df[weather_cols].notna().all(axis=1)) &
            (df['stn'] != stn) &
            (df['stn'].isin(stn_coords))
        ]

        if candidates.empty:
            continue

        # 거리 계산 후 가장 가까운 관측소 선택
        dists = candidates['stn'].apply(
            lambda other_stn: haversine(
                stn_coords[stn]['lat'], stn_coords[stn]['lon'],
                stn_coords[other_stn]['lat'], stn_coords[other_stn]['lon']
            )
        )
        nearest_idx = dists.idxmin()
        nearest_row = candidates.loc[nearest_idx]

        for col in missing_cols:
            df_filled.at[idx, col] = nearest_row[col]
            fill_stat[col] += 1

        fill_count += 1

        if example_log is None:
            example_log = {
                '원래 stn': stn,
                '결측 열': missing_cols,
                '대체한 stn': nearest_row['stn'],
                '날짜': tm
            }

    print(f"✅ 총 채워진 행 수: {fill_count}")
    print("📊 채운 변수별 개수:")
    for col, cnt in fill_stat.items():
        print(f"  - {col}: {cnt}")

    if example_log:
        print("\n🔍 예시 로그:")
        for k, v in example_log.items():
            print(f"  {k}: {v}")
    else:
        print("📭 채운 예시 없음 (결측 없음 또는 대체 불가)")

    return df_filled

def group_address_for_train(full_df: pd.DataFrame) -> pd.DataFrame:

    # ✅ 1. 먼저 address_gu별로 sub_address 단위 신고 건수 평균 집계
    grouped_sub = full_df.groupby(['address_gu', 'sub_address'])['call_count'].mean().reset_index()
    grouped_sub.rename(columns={'call_count': 'mean_call_count'}, inplace=True)

    # ✅ 2. address_gu별로 평균 신고건수의 분포 통계 요약 (std, IQR 등)
    summary = grouped_sub.groupby('address_gu')['mean_call_count'].agg(
        ['mean', 'std', 'min', 'max', 'median', lambda x: np.percentile(x, 75) - np.percentile(x, 25)])
    summary.columns = ['mean', 'std', 'min', 'max', 'median', 'IQR']

    # ✅ 3. 통합 가능성 판단 기준
    # - 표준편차(std)와 IQR(사분위 범위)가 작으면 sub_address 간 편차가 적음 → 통합 가능
    # - 여기서는 임계값을 std < 0.5 and IQR < 0.5 로 설정 (도메인에 따라 조절 가능)
    summary['통합_권장_여부'] = summary.apply(
        lambda row: '✅ 통합 추천' if row['std'] < 0.5 and row['IQR'] < 0.5 else '❗ 유지 추천',
        axis=1
    )

    # 먼저 통합 판단 결과(summary)에서 '✅ 통합 추천'인 구만 필터링
    merge_targets = summary[summary['통합_권장_여부'] == '✅ 통합 추천'].index.tolist()

    # df_nearfill에서 sub_address를 복사한 새로운 컬럼 생성 (안전한 변경)
    full_df['sub_address_merged'] = full_df['sub_address']

    # sub_address를 address_gu로 치환할 대상만 치환
    full_df.loc[full_df['address_gu'].isin(merge_targets), 'sub_address_merged'] = \
        full_df.loc[full_df['address_gu'].isin(merge_targets), 'address_gu']
    return full_df

def group_address_for_test(full_df: pd.DataFrame, merge_targets: list) -> pd.DataFrame:
    """
    사전 저장된 merge_targets 리스트를 바탕으로
    sub_address_merged 컬럼을 생성합니다.
    - 통합 추천된 address_gu 에 대해서만 sub_address를 address_gu로 대체

    Args:
        full_df (pd.DataFrame): 전처리 대상 데이터 (test)
        merge_targets (list): 통합할 address_gu 리스트 (train에서 저장된 것)

    Returns:
        pd.DataFrame: sub_address_merged가 추가된 DataFrame
    """
    full_df = full_df.copy()
    full_df['sub_address_merged'] = full_df['sub_address']

    # merge_targets에 포함된 구만 address_gu로 덮어쓰기
    full_df.loc[full_df['address_gu'].isin(merge_targets), 'sub_address_merged'] = \
        full_df.loc[full_df['address_gu'].isin(merge_targets), 'address_gu']

    return full_df


def extract_and_save_merge_targets(full_df: pd.DataFrame, save_path: str = "model_data/merge_targets.pkl") -> list:


    os.makedirs(save_path.split("/")[0], exist_ok=True)
    # sub_address 평균 신고 건수 기준 통계 계산
    grouped = (
        full_df.groupby(['address_gu', 'sub_address'])['call_count']
        .mean().reset_index()
    )
    summary = grouped.groupby('address_gu')['call_count'].agg(
        ['mean', 'std', lambda x: np.percentile(x, 75) - np.percentile(x, 25)]
    )
    summary.columns = ['mean', 'std', 'IQR']

    # 통합 기준
    summary['merge_flag'] = summary.apply(
        lambda row: row['std'] < 0.5 and row['IQR'] < 0.5, axis=1
    )

    merge_targets = summary[summary['merge_flag']].index.tolist()

    # pickle 저장
    with open(save_path, 'wb') as f:
        pickle.dump(merge_targets, f)

    print(f"✅ merge_targets 저장 완료: {save_path}")
    return merge_targets

def load_merge_targets(path: str = "merge_targets.pkl") -> list:
    with open(path, 'rb') as f:
        merge_targets = pickle.load(f)
    print(f"✅ merge_targets 불러오기 완료 ({len(merge_targets)}개 구): {path}")
    return merge_targets