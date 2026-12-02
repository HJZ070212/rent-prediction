from pathlib import Path
import sys

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
FEATURE_COLUMNS = [
    "전용면적(m²)",
    "보증금(만원)",
    "층",
    "건축년도",
    "is_episode",
]


def read_float(prompt, minimum=None):
    value = float(input(prompt))
    if minimum is not None and value < minimum:
        raise ValueError(f"{prompt.split('(')[0].strip()} 값은 {minimum} 이상이어야 합니다.")
    return value


def predict_rent():
    if not MODEL_PATH.is_file():
        print("저장된 모델이 없습니다. 먼저 train.py를 실행해 모델을 학습해 주세요.")
        return

    model = joblib.load(MODEL_PATH)
    print("\n===== 월세 예측 =====")
    try:
        area = read_float("전용면적을 입력하세요(m²): ", minimum=0)
        deposit = read_float("보증금을 입력하세요(만원): ", minimum=0)
        floor = int(input("층수를 입력하세요: "))
        year = int(input("건축연도를 입력하세요: "))
        episode_answer = input("에피소드 수유 838입니까? (예/아니요): ").strip()
        if episode_answer not in {"예", "아니요"}:
            raise ValueError(
                "에피소드 수유 838 여부는 '예' 또는 '아니요'로 입력해 주세요."
            )
    except ValueError as error:
        print(f"입력 오류: {error}")
        return

    input_data = pd.DataFrame(
        [[area, deposit, floor, year, int(episode_answer == "예")]],
        columns=FEATURE_COLUMNS,
    )
    prediction = model.predict(input_data)[0]
    print(f"예상 월세: {prediction:.2f}만 원")


def main():
    while True:
        print("\n===== 월세 예측 시스템 =====")
        print("1. 주택 정보로 월세 예측")
        print("2. 보증금 조건별 월세 비교 (준비 중)")
        print("3. 에피소드 수유 838과 주변 오피스텔 예측 월세 비교 (준비 중)")
        print("0. 종료")

        choice = input("메뉴 번호를 선택하세요: ").strip()
        if choice == "1":
            predict_rent()
        elif choice in {"2", "3"}:
            print("선택한 기능은 다음 단계에서 제공할 예정입니다.")
        elif choice == "0":
            print("프로그램을 종료합니다.")
            return 0
        else:
            print("올바른 메뉴 번호를 입력해 주세요.")


if __name__ == "__main__":
    sys.exit(main())
