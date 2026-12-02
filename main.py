import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_excel("rent_data.xlsx", header=12)
df.columns = [("전용면적(m²)" if str(c).startswith("전용면적") else str(c).strip()) for c in df.columns]
df = df[df["전월세구분"] == "월세"].copy()

columns = ["단지명", "전용면적(m²)", "보증금(만원)",
           "월세금(만원)", "층", "건축년도"]

df = df[columns].copy()

for col in columns[1:]:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", ""),
        errors="coerce"
    )

df = df.dropna()

episode = df[df["단지명"] == "에피소드 수유 838"]

print("전체 월세 데이터 수:", len(df))
print("전체 평균 월세:", round(df["월세금(만원)"].mean(), 2))
print("Episode 데이터 수:", len(episode))
print("Episode 평균 월세:", round(episode["월세금(만원)"].mean(), 2))
print("Episode 최고 월세:", episode["월세금(만원)"].max())
print("Episode 최저 월세:", episode["월세금(만원)"].min())
print("Episode 평균 면적:", round(episode["전용면적(m²)"].mean(), 2))

plt.bar(["All samples", "Episode 838"],
        [df["월세금(만원)"].mean(),
         episode["월세금(만원)"].mean()])

plt.ylabel("Monthly Rent (10,000 KRW)")
plt.title("Average Monthly Rent Comparison")
plt.savefig("rent_comparison.png")
plt.close()

df["is_episode"] = (df["단지명"] == "에피소드 수유 838").astype(int)

X = df[["전용면적(m²)", "보증금(만원)", "층", "건축년도", "is_episode"]]
y = df["월세금(만원)"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("학습 데이터 수:", len(X_train))
print("테스트 데이터 수:", len(X_test))
print("평균 예측 오차:", mean_absolute_error(y_test, predictions))
print("R2 점수:", r2_score(y_test, predictions))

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