import pandas as pd
import matplotlib.pyplot as plt

# # 3. 수치형 변수만 선택
# num_cols = call119_df.select_dtypes(include=['int64', 'float64']).columns
# grouped_call_df = call119_df.groupby('call119_train.address_gu')
# grouped_stats = call119_df.groupby('call119_train.address_gu')[num_cols].agg(['mean', 'std'])
# grouped_stats.to_csv('test.csv', index=False, encoding='utf-8')
#
# print(grouped_call_df[num_cols].describe())
# result_call119 = pearson_coefficient(call119_df)
# result_call119.to_csv('pearson_call119.csv', index=False, encoding='utf-8')
# result_cat119 = pearson_coefficient(cat119_df)
# result_call119.to_csv('pearson_cat119.csv', index=False, encoding='utf-8')
#
# result_call119 = spearman_coefficient(call119_df)
# result_call119.to_csv('spearman_call119.csv', index=False, encoding='utf-8')
# result_cat119 = spearman_coefficient(cat119_df)
# result_call119.to_csv('spearman_cat119.csv', index=False, encoding='utf-8')


def pearson_coefficient(df):

    # 2) 수치형 컬럼만 골라서 상관 행렬 계산
    num_cols = df.select_dtypes(include="number")
    corr_mat = num_cols.corr(method="pearson")   # (행, 열) = (변수, 변수)

    # ----------- (A) 표로 확인 -----------
    print(corr_mat.round(3))     # 소수점 3자리로 보기 좋게 출력
    # -------------------------------------

    # ----------- (B) 히트맵 --------------
    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(corr_mat, aspect="auto")   # 기본 colormap 사용(색상 직접 지정 X)
    ax.set_xticks(range(len(corr_mat.columns)))
    ax.set_yticks(range(len(corr_mat.columns)))
    ax.set_xticklabels(corr_mat.columns, rotation=90)
    ax.set_yticklabels(corr_mat.columns)
    ax.set_title("Correlation matrix (Pearson)")
    fig.colorbar(im, ax=ax, fraction=0.045)

    plt.tight_layout()
    plt.show()
    # -------------------------------------
    return corr_mat

def spearman_coefficient(df):

    # 2) 수치형 컬럼만 골라서 상관 행렬 계산
    num_cols = df.select_dtypes(include="number")
    corr_mat = num_cols.corr(method="spearman")   # (행, 열) = (변수, 변수)

    # ----------- (A) 표로 확인 -----------
    print(corr_mat.round(3))     # 소수점 3자리로 보기 좋게 출력
    # -------------------------------------

    # ----------- (B) 히트맵 --------------
    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(corr_mat, aspect="auto")   # 기본 colormap 사용(색상 직접 지정 X)
    ax.set_xticks(range(len(corr_mat.columns)))
    ax.set_yticks(range(len(corr_mat.columns)))
    ax.set_xticklabels(corr_mat.columns, rotation=90)
    ax.set_yticklabels(corr_mat.columns)
    ax.set_title("Correlation matrix (Spearman)")
    fig.colorbar(im, ax=ax, fraction=0.045)

    plt.tight_layout()
    plt.show()
    # -------------------------------------
    return corr_mat
