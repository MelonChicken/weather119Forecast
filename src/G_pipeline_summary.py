import joblib

# 모델 불러오기
pipeline = joblib.load("model_retrained_final/retrained_pipeline.pkl")

# 구성요소 요약 텍스트 생성
with open("best_pipeline_summary_retrained.txt", "w", encoding="utf-8") as f:
    f.write("=== PIPELINE STEPS ===\n")
    for name, step in pipeline.named_steps.items():
        f.write(f"\n[{name}]\n{str(step)}\n")

    f.write("\n=== MODEL COEFFICIENTS ===\n")
    if hasattr(pipeline.named_steps["model"], "coef_"):
        f.write(str(pipeline.named_steps["model"].coef_))
    if hasattr(pipeline.named_steps["model"], "alpha"):
        f.write(f"\nAlpha: {pipeline.named_steps['model'].alpha}")
