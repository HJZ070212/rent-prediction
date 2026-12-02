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


def read_episode_flag():
    episode_answer = input("에피소드 수유 838입니까? (예/아니요): ").strip()
    if episode_answer not in {"예", "아니요"}:
        raise ValueError(
            "에피소드 수유 838 여부는 '예' 또는 '아니요'로 입력해 주세요."
        )
    return int(episode_answer == "예")


def load_model():
    if not MODEL_PATH.is_file():
        print("저장된 모델이 없습니다. 먼저 train.py를 실행해 모델을 학습해 주세요.")
        return None
    return joblib.load(MODEL_PATH)


def predict_rent():
    model = load_model()
    if model is None:
        return

    print("\n===== 월세 예측 =====")
    try:
        area = read_float("전용면적을 입력하세요(m²): ", minimum=0)
        deposit = read_float("보증금을 입력하세요(만원): ", minimum=0)
        floor = int(input("층수를 입력하세요: "))
        year = int(input("건축연도를 입력하세요: "))
        is_episode = read_episode_flag()
    except ValueError as error:
        print(f"입력 오류: {error}")
        return

    input_data = pd.DataFrame(
        [[area, deposit, floor, year, is_episode]],
        columns=FEATURE_COLUMNS,
    )
    prediction = model.predict(input_data)[0]
    print(f"예상 월세: {prediction:.2f}만 원")


def compare_deposits():
    model = load_model()
    if model is None:
        return

    print("\n===== 보증금 조건별 월세 비교 =====")
    try:
        area = read_float("전용면적을 입력하세요(m²): ", minimum=0)
        floor = int(input("층수를 입력하세요: "))
        year = int(input("건축연도를 입력하세요: "))
        is_episode = read_episode_flag()
        first_deposit = read_float("첫 번째 보증금을 입력하세요(만원): ", minimum=0)
        second_deposit = read_float("두 번째 보증금을 입력하세요(만원): ", minimum=0)
        if first_deposit == second_deposit:
            raise ValueError("서로 다른 보증금 금액을 입력해 주세요.")
    except ValueError as error:
        print(f"입력 오류: {error}")
        return

    input_data = pd.DataFrame(
        [
            [area, first_deposit, floor, year, is_episode],
            [area, second_deposit, floor, year, is_episode],
        ],
        columns=FEATURE_COLUMNS,
    )
    first_rent, second_rent = model.predict(input_data)
    rent_difference = first_rent - second_rent

    print(f"첫 번째 보증금({first_deposit:g}만 원)의 예상 월세: {first_rent:.2f}만 원")
    print(f"두 번째 보증금({second_deposit:g}만 원)의 예상 월세: {second_rent:.2f}만 원")
    if rent_difference > 0:
        comparison = "첫 번째 조건의 월세가 더 높습니다."
    elif rent_difference < 0:
        comparison = "두 번째 조건의 월세가 더 높습니다."
    else:
        comparison = "두 조건의 예상 월세가 같습니다."
    print(f"예상 월세 차액: {abs(rent_difference):.2f}만 원 ({comparison})")


def compare_episode_rent():
    model = load_model()
    if model is None:
        return

    print("\n===== 에피소드 수유 838과 주변 오피스텔 월세 비교 =====")
    try:
        area = read_float("전용면적을 입력하세요(m²): ", minimum=0)
        deposit = read_float("보증금을 입력하세요(만원): ", minimum=0)
        floor = int(input("층수를 입력하세요: "))
        year = int(input("건축연도를 입력하세요: "))
    except ValueError as error:
        print(f"입력 오류: {error}")
        return

    input_data = pd.DataFrame(
        [
            [area, deposit, floor, year, 1],
            [area, deposit, floor, year, 0],
        ],
        columns=FEATURE_COLUMNS,
    )
    episode_rent, nearby_rent = model.predict(input_data)
    rent_difference = episode_rent - nearby_rent

    print(f"에피소드 수유 838의 예상 월세: {episode_rent:.2f}만 원")
    print(f"주변 오피스텔의 예상 월세: {nearby_rent:.2f}만 원")
    if rent_difference > 0:
        comparison = "에피소드 수유 838의 예측 월세가 더 높습니다."
    elif rent_difference < 0:
        comparison = "주변 오피스텔의 예측 월세가 더 높습니다."
    else:
        comparison = "두 조건의 예상 월세가 같습니다."
    print(f"예상 월세 차액: {abs(rent_difference):.2f}만 원 ({comparison})")
    print("예측 결과는 참고용이며 실제 계약 조건에 따라 달라질 수 있습니다.")


def main():
    while True:
        print("\n===== 월세 예측 시스템 =====")
        print("1. 주택 정보로 월세 예측")
        print("2. 보증금 조건별 월세 비교")
        print("3. 에피소드 수유 838과 주변 오피스텔 예측 월세 비교")
        print("0. 종료")

        choice = input("메뉴 번호를 선택하세요: ").strip()
        if choice == "1":
            predict_rent()
        elif choice == "2":
            compare_deposits()
        elif choice == "3":
            compare_episode_rent()
        elif choice == "0":
            print("프로그램을 종료합니다.")
            return 0
        else:
            print("올바른 메뉴 번호를 입력해 주세요.")


if __name__ == "__main__":
    sys.exit(main())
