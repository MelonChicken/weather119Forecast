import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from D_coefficient import *

plt.rc('font', family='Malgun Gothic')
plt.rcParams['axes.unicode_minus'] = False  # 마이너스 깨짐 방지

# 1. 데이터 불러오기
df = pd.read_csv("full_df_test.csv")
df['tm'] = pd.to_datetime(df['tm'])

# 2. 월별 평균 신고 건수
df['year_month'] = df['tm'].dt.to_period('M').astype(str)
monthly_avg = df.groupby('year_month')['call_count'].mean().reset_index()

plt.figure(figsize=(10, 5))
sns.lineplot(data=monthly_avg, x='year_month', y='call_count', marker='o')
plt.xticks(rotation=45)
plt.title('월별 평균 119 신고 건수')
plt.ylabel('평균 신고 건수')
plt.xlabel('연-월')
plt.tight_layout()
plt.grid()
plt.show()

# 3. 요일별 평균 신고 건수
weekday_avg = df.groupby('weekday')['call_count'].mean()
weekday_labels = ['월', '화', '수', '목', '금', '토', '일']

plt.figure(figsize=(7, 4))
sns.barplot(x=weekday_labels, y=weekday_avg.values, palette='Blues')
plt.title('요일별 평균 신고 건수')
plt.ylabel('평균 신고 건수')
plt.xlabel('요일')
plt.tight_layout()
plt.grid(axis='y')
plt.show()

# 4. 공휴일 vs 주말 vs 평일 비교
df['day_type'] = df.apply(
    lambda row: '공휴일' if row['is_holiday'] == 1 else ('주말' if row['is_weekend'] == 1 else '평일'),
    axis=1
)

daytype_avg = df.groupby('day_type')['call_count'].mean().reindex(['평일', '주말', '공휴일'])

plt.figure(figsize=(6, 4))
sns.barplot(x=daytype_avg.index, y=daytype_avg.values, palette='Set2')
plt.title('평일/주말/공휴일 신고 건수 비교')
plt.ylabel('평균 신고 건수')
plt.xlabel('날짜 유형')
plt.tight_layout()
plt.grid(axis='y')
plt.show()

# 5. 상관계수 시각화
pearson_df = pearson_coefficient(df)
spearman_df = spearman_coefficient(df)

pearson_df.to_csv('pearson_df_test.csv', index=False, encoding='utf-8')
spearman_df.to_csv('spearman_df_test.csv', index=False, encoding='utf-8')


# 6. 산점도 + 회귀선 시각화
# 시각화 대상 변수 설정
variables = ['temp_mean', 'humid_mean', 'rn_day', 'ws_ins_max']
titles = ['평균 기온', '평균 습도', '일 강수량', '순간 풍속']
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for ax, var, title in zip(axes.flat, variables, titles):
    sns.regplot(
        data=df,
        x=var,
        y='call_count',
        ax=ax,
        scatter_kws={'alpha': 0.3, 's': 10},
        line_kws={'color': 'red'}
    )
    ax.set_title(f'{title} vs 119 신고 건수')
    ax.set_xlabel(title)
    ax.set_ylabel('신고 건수')

plt.tight_layout()
plt.show()