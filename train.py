from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "rent_data.xlsx"
MODEL_PATH = PROJECT_DIR / "model.joblib"
PREDICTION_PLOT_PATH = PROJECT_DIR / "prediction_result.png"
FEATURE_COLUMNS = [
    "전용면적(m²)",
    "보증금(만원)",
    "층",
    "건축년도",
    "is_episode",
]
TARGET_COLUMN = "월세금(만원)"


def load_data():
    df = pd.read_excel(DATA_PATH, header=12)
    df.columns = [
        "전용면적(m²)" if str(column).startswith("전용면적") else str(column).strip()
        for column in df.columns
    ]

    required_columns = [
        "단지명",
        "전월세구분",
        "전용면적(m²)",
        "보증금(만원)",
        TARGET_COLUMN,
        "층",
        "건축년도",
    ]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"필수 데이터 열이 없습니다: {', '.join(missing_columns)}")

    df = df.loc[df["전월세구분"] == "월세", required_columns[:1] + required_columns[2:]].copy()
    numeric_columns = [
        "전용면적(m²)",
        "보증금(만원)",
        TARGET_COLUMN,
        "층",
        "건축년도",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        )

    df = df.dropna(subset=numeric_columns)
    if df.empty:
        raise ValueError("전처리 후 학습에 사용할 월세 데이터가 없습니다.")

    df["is_episode"] = (df["단지명"] == "에피소드 수유 838").astype(int)
    return df


def main():
    df = load_data()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "선형 회귀": (
            make_pipeline(StandardScaler(), LinearRegression()),
            {"linearregression__fit_intercept": [True, False]},
        ),
        "결정 트리": (
            DecisionTreeRegressor(random_state=42),
            {
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "랜덤 포레스트": (
            RandomForestRegressor(random_state=42),
            {
                "n_estimators": [100, 200],
                "max_depth": [None, 10],
                "min_samples_leaf": [1, 2],
                "max_features": [1.0, "sqrt"],
            },
        ),
    }

    searches = {}
    for model_name, (estimator, parameter_grid) in models.items():
        search = GridSearchCV(
            estimator=estimator,
            param_grid=parameter_grid,
            scoring="neg_mean_absolute_error",
            cv=cross_validation,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        searches[model_name] = search

    best_name, best_search = max(
        searches.items(),
        key=lambda item: item[1].best_score_,
    )
    best_model = best_search.best_estimator_
    joblib.dump(best_model, MODEL_PATH)
    best_predictions = best_model.predict(X_test)

    print(f"전체 월세 데이터 수: {len(df)}")
    print(f"학습 데이터 수: {len(X_train)}")
    print(f"테스트 데이터 수: {len(X_test)}")
    print("\n===== 교차 검증 및 테스트 결과 =====")
    for model_name, search in searches.items():
        predictions = search.best_estimator_.predict(X_test)
        cv_mae = -search.best_score_
        test_mae = mean_absolute_error(y_test, predictions)
        test_r2 = r2_score(y_test, predictions)
        print(
            f"{model_name}: 교차 검증 MAE {cv_mae:.2f}만 원, "
            f"테스트 MAE {test_mae:.2f}만 원, 테스트 R² {test_r2:.4f}"
        )
        print(f"  최적 매개변수: {search.best_params_}")

    print(f"\n교차 검증 기준 최적 모델: {best_name}")
    print(f"최적 모델 테스트 MAE: {mean_absolute_error(y_test, best_predictions):.2f}만 원")
    print(f"최적 모델 테스트 R²: {r2_score(y_test, best_predictions):.4f}")
    print(f"모델 저장 위치: {MODEL_PATH}")

    low = min(y_test.min(), best_predictions.min())
    high = max(y_test.max(), best_predictions.max())
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_predictions, alpha=0.6)
    plt.plot([low, high], [low, high], "r--")
    plt.xlabel("Actual Monthly Rent (10,000 KRW)")
    plt.ylabel("Predicted Monthly Rent (10,000 KRW)")
    plt.title("Actual vs. Predicted Monthly Rent (Tuned Best Model)")
    plt.tight_layout()
    plt.savefig(PREDICTION_PLOT_PATH, dpi=300)
    plt.close()
    print(f"최적 모델 테스트 예측 그래프 저장 위치: {PREDICTION_PLOT_PATH}")


if __name__ == "__main__":
    main()
