import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from train import FEATURE_COLUMNS, MODEL_PATH, TARGET_COLUMN, load_data

df = load_data()
episode = df[df["단지명"] == "에피소드 수유 838"]

print("전체 월세 데이터 수:", len(df))
print("전체 평균 월세:", round(df["월세금(만원)"].mean(), 2))
print("에피소드 데이터 수:", len(episode))
print("에피소드 평균 월세:", round(episode[TARGET_COLUMN].mean(), 2))
print("에피소드 최고 월세:", episode[TARGET_COLUMN].max())
print("에피소드 최저 월세:", episode[TARGET_COLUMN].min())
print("에피소드 평균 면적:", round(episode["전용면적(m²)"].mean(), 2))

plt.bar(["All samples", "Episode 838"],
        [df[TARGET_COLUMN].mean(), episode[TARGET_COLUMN].mean()])

plt.ylabel("Monthly Rent (10,000 KRW)")
plt.title("Average Monthly Rent Comparison")
plt.savefig("rent_comparison.png")
plt.close()

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

if not MODEL_PATH.is_file():
    raise FileNotFoundError("저장된 모델이 없습니다. 먼저 train.py를 실행해 주세요.")
model = joblib.load(MODEL_PATH)

predictions = model.predict(X_test)

print("학습 데이터 수:", len(X_train))
print("테스트 데이터 수:", len(X_test))
print(f"평균 절대 오차(MAE): {mean_absolute_error(y_test, predictions):.2f}만 원")
print(f"결정계수(R²): {r2_score(y_test, predictions):.4f}")

print("\n===== 월세 예측 시스템 =====")

area = float(input("전용면적을 입력하세요(m2): "))
deposit = float(input("보증금을 입력하세요(만원): "))
floor = int(input("층수를 입력하세요: "))
year = int(input("건축연도를 입력하세요: "))
is_episode = int(input("에피소드 수유 838 여부 (1=예, 0=아니요): "))

new_data = pd.DataFrame(
    [[area, deposit, floor, year, is_episode]],
    columns=X.columns
)

result = model.predict(new_data)

print("예상 월세:", round(result[0], 2), "만원")

plt.figure(figsize=(7, 6))
plt.scatter(y_test, predictions, alpha=0.6)

low = min(y_test.min(), predictions.min())
high = max(y_test.max(), predictions.max())

plt.plot([low, high], [low, high], "r--")
plt.xlabel("Actual Monthly Rent")
plt.ylabel("Predicted Monthly Rent")
plt.title("Actual vs Predicted Rent")
plt.tight_layout()
plt.savefig("prediction_result.png", dpi=300)
plt.show()