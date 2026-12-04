"""Быстрые проверки данных и импортируемости модулей проекта."""
import contextlib
import io
import importlib
import pandas as pd
import dataset

def run_checks():
    assert isinstance(dataset.df, pd.DataFrame)
    assert dataset.df.shape == (1500, 16)
    assert int(dataset.df["Water Treatment Method"].isna().sum()) == 373
    assert dataset.df[["Country", "Region", "Water Source Type"]].isna().sum().sum() == 0
    report = dataset.build_report(dataset.df)
    assert "(1500, 16)" in report
    assert "Water Treatment Method" in report
    # Импорт модулей приложений не должен запускать графический интерфейс.
    for name in ("visual_app", "data_scatter", "data_visual", "data_draw"):
        importlib.import_module(name)
    print("Проверки данных и импортов пройдены.")

if __name__ == "__main__":
    run_checks()
