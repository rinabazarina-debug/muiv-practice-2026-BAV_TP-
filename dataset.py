"""Задание 1. Загрузка и анализ исходного набора данных."""
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
REPORT_PATH = BASE_DIR / "report.txt"

# По требованиям задания данные доступны как dataset.df после импорта модуля.
df = pd.read_csv(DATA_PATH)

# Столбцы, имеющие смысл категорий, определяются по содержанию, а не только по dtype.
CATEGORICAL_COLUMNS = [
    "Country", "Region", "Water Source Type", "Water Treatment Method"
]
IDENTIFIER_COLUMNS = ["Unnamed: 0"]


def build_report(data: pd.DataFrame) -> str:
    lines = []
    lines.append("РАЗМЕР НАБОРА ДАННЫХ")
    lines.append(str(data.shape))
    lines.append("\nТИПЫ ДАННЫХ")
    lines.append(str(data.dtypes))
    lines.append("\nКОЛИЧЕСТВО ПРОПУСКОВ")
    lines.append(str(data.isna().sum()))
    lines.append("\nОПИСАТЕЛЬНАЯ СТАТИСТИКА ЧИСЛОВЫХ СТОЛБЦОВ")
    numeric = data.select_dtypes(include="number").drop(
        columns=IDENTIFIER_COLUMNS, errors="ignore"
    )
    if not numeric.empty:
        stats = pd.DataFrame({
            "среднее": numeric.mean(),
            "медиана": numeric.median(),
            "стандартное отклонение": numeric.std()
        }).round(2)
        lines.append(stats.to_string())
    lines.append("\nЧАСТОТЫ КАТЕГОРИАЛЬНЫХ ЗНАЧЕНИЙ")
    for column in CATEGORICAL_COLUMNS:
        if column in data.columns:
            lines.append(f"\n{column}")
            lines.append(data[column].value_counts(dropna=False).to_string())
    return "\n".join(lines)


def main() -> None:
    report = build_report(df)
    print(report)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nОтчёт сохранён: {REPORT_PATH}")


if __name__ == "__main__":
    main()
