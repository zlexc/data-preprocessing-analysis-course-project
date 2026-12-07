"""Automated verification suite for the Kazakhstan 2019 auto sales course project.

Usage:
    uv run python tests/test_course_project.py
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/tmp/mpl"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from clean_data import (
    CATEGORY_COLUMNS,
    DROP_COLUMNS,
    FINAL_COLUMN_ORDER,
    clean_autokz_data,
    load_raw_data,
)

RAW_CSV = PROJECT_DIR / "autokz2019.csv"
CLEAN_CSV = PROJECT_DIR / "autokz2019_clean.csv"
NOTEBOOK_PATH = PROJECT_DIR / "kazakhstan_auto_analysis.ipynb"
REPORT_PATH = PROJECT_DIR / "report.md"


def test_cleaning_pipeline() -> None:
    raw_df = load_raw_data(RAW_CSV)
    assert raw_df.shape == (39966, 25), f"Unexpected raw shape: {raw_df.shape}"

    df, audit = clean_autokz_data(raw_df)

    # 1. Columns and row integrity
    assert list(df.columns) == FINAL_COLUMN_ORDER, f"Column mismatch: {list(df.columns)}"
    for dropped in DROP_COLUMNS + ["Год", "Месяц", "year", "month"]:
        assert dropped not in df.columns, f"Column should be dropped: {dropped}"
    assert int(df.isna().all(axis=1).sum()) == 0, "Found fully empty rows"
    assert len(df) == 39959, f"Expected 39959 clean rows, got {len(df)}"
    assert (df["quantity"] > 0).all(), "Found non-positive quantity in clean dataset"
    assert df["quantity"].notna().all(), "Found NaN quantity in clean dataset"

    # 2. ISO ALPHA-3 country codes
    countries = set(df["country"].dropna().unique())
    assert len(countries) == 19, f"Expected 19 countries, got {len(countries)}"
    assert all(re.fullmatch(r"[A-Z]{3}", c) for c in countries), f"Invalid ALPHA-3: {countries}"

    # 3. Categorical columns & allowed values
    for col in CATEGORY_COLUMNS:
        assert isinstance(df[col].dtype, pd.CategoricalDtype), f"{col} must be category dtype"

    assert set(df["fuel_type"].dropna().unique()) == {"F", "D", "E", "HYB"}
    assert set(df["transmission"].dropna().unique()) == {"Автомат", "Механика"}
    assert set(df["drive_type"].dropna().unique()) == {"4WD", "FWD", "2WD", "RWD"}

    # 4. sale_date datetime & month-end invariant
    assert pd.api.types.is_datetime64_any_dtype(df["sale_date"]), "sale_date must be datetime"
    assert bool(df["sale_date"].dt.is_month_end.all()), "All sale_date values must be month-end"
    assert str(df["sale_date"].min().date()) == "2019-01-31"
    assert str(df["sale_date"].max().date()) == "2019-09-30"

    # 5. Company deduplication
    assert df["company"].nunique() == 33, f"Expected 33 companies, got {df['company'].nunique()}"
    assert "Mercur Auto" in set(df["company"].unique())
    assert "Mercur Autos" not in set(df["company"].unique())
    assert (df["company"] == df["company"].str.strip()).all(), "Untrimmed whitespace in company"

    # 6. Engine volume anomalies fixed
    niva_vols = df.loc[(df["brand"] == "Chevrolet") & (df["model"] == "Niva"), "engine_volume"].dropna()
    assert (niva_vols == 1.7).all(), f"Unexpected Chevrolet Niva engine volumes: {niva_vols.unique()}"

    polo_vols = df.loc[(df["brand"] == "Volkswagen") & (df["model"] == "Polo"), "engine_volume"].dropna()
    assert polo_vols.max() <= 2.5, f"Unexpected VW Polo max engine volume: {polo_vols.max()}"

    isuzu_vols = df.loc[(df["brand"] == "Isuzu") & (df["model"] == "NMR"), "engine_volume"].dropna()
    assert isuzu_vols.max() <= 5.0, f"Unexpected Isuzu NMR max engine volume: {isuzu_vols.max()}"

    ev_eng = df.loc[df["fuel_type"] == "E", "engine_volume"]
    assert ev_eng.isna().all(), "EVs must have NaN engine_volume"
    assert audit["shifted_renault_rows_fixed"] == 37

    # 7. Title Case regions and oblasts
    assert "ЭКСПОРТ" not in set(df["region"].unique())
    assert "Экспорт" in set(df["region"].unique())
    assert "г.Алматы" not in set(df["oblast"].unique())
    assert "Г. Алматы" in set(df["oblast"].unique())

    # 8. Arithmetic consistency & totals
    max_diff = float((df["price_usd"] * df["quantity"] - df["total_sales_usd"]).abs().max())
    assert max_diff <= 1.0, f"price_usd * quantity deviates from total_sales_usd by {max_diff}"
    assert int(df["quantity"].sum()) == 53875
    assert abs(float(df["total_sales_usd"].sum()) - 1349194563.40) < 1.0

    print("[PASS] test_cleaning_pipeline")


def test_clean_csv_reload() -> None:
    assert CLEAN_CSV.exists(), f"Missing {CLEAN_CSV}"
    reloaded = pd.read_csv(CLEAN_CSV, parse_dates=["sale_date"])
    assert reloaded.shape == (39959, 17), f"Unexpected CSV shape: {reloaded.shape}"
    assert list(reloaded.columns) == FINAL_COLUMN_ORDER
    assert int(reloaded["quantity"].sum()) == 53875
    assert abs(float(reloaded["total_sales_usd"].sum()) - 1349194563.40) < 1.0
    assert bool(reloaded["sale_date"].dt.is_month_end.all())
    print("[PASS] test_clean_csv_reload")


def test_notebook_structure_and_execution() -> None:
    assert NOTEBOOK_PATH.exists(), f"Missing {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4

    all_markdown = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"
    )
    assert "Фёдор Симонов" in all_markdown, "Author name missing in notebook"

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 15, f"Expected >= 15 code cells, found {len(code_cells)}"

    # Saved notebook output verification
    saved_pngs = 0
    for expected_idx, cell in enumerate(code_cells, start=1):
        assert cell["execution_count"] == expected_idx, (
            f"Non-sequential execution_count: expected {expected_idx}, got {cell['execution_count']}"
        )
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Saved error in cell {expected_idx}"
            if out.get("output_type") == "stream":
                assert out.get("name") != "stderr", f"Saved stderr in cell {expected_idx}"
            if out.get("output_type") == "display_data" and "image/png" in out.get("data", {}):
                saved_pngs += 1

    assert saved_pngs >= 8, f"Expected >= 8 embedded PNG charts, found {saved_pngs}"

    # Live fresh execution of every cell in PROJECT_DIR
    orig_cwd = Path.cwd()
    os.chdir(PROJECT_DIR)
    ns: dict[str, object] = {"__name__": "__main__"}
    live_pngs = 0

    def _silent_show(*args: object, **kwargs: object) -> None:
        nonlocal live_pngs
        live_pngs += len(plt.get_fignums())
        plt.close("all")

    orig_show = plt.show
    plt.show = _silent_show  # type: ignore[assignment]
    try:
        for i, cell in enumerate(code_cells, start=1):
            code_str = "".join(cell["source"])
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            tree = ast.parse(code_str, mode="exec")
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last_expr = ast.Expression(tree.body.pop().value)
                    if tree.body:
                        exec(compile(tree, f"<nb-cell-{i}>", "exec"), ns)
                    eval(compile(last_expr, f"<nb-cell-{i}>", "eval"), ns)
                else:
                    exec(compile(tree, f"<nb-cell-{i}>", "exec"), ns)
            assert err_buf.getvalue() == "", f"Live stderr in cell {i}: {err_buf.getvalue()}"
    finally:
        plt.show = orig_show  # type: ignore[assignment]
        plt.close("all")
        os.chdir(orig_cwd)

    assert live_pngs == saved_pngs, f"Chart count mismatch: live={live_pngs}, saved={saved_pngs}"
    assert ns["ma_units"] == 650
    assert ns["ma_vwgr_units"] == 426
    assert ns["adj_units"] == 1076
    assert abs(float(ns["ma_rev"]) - 19355276.10) < 1.0  # type: ignore[arg-type]

    print(
        f"[PASS] test_notebook_structure_and_execution "
        f"({len(code_cells)} code cells executed cleanly, {live_pngs} PNG charts)"
    )


def test_report_completeness() -> None:
    assert REPORT_PATH.exists(), f"Missing {REPORT_PATH}"
    text = REPORT_PATH.read_text(encoding="utf-8")
    words = re.findall(r"[А-Яа-яЁёA-Za-z0-9]+", text)
    assert len(words) >= 350, f"Report too short: {len(words)} words (minimum 350)"

    required_phrases = [
        "Фёдор Симонов",
        "Введение",
        "Актуальность",
        "Цель работы",
        "Техническая цель",
        "Аналитическая цель",
        "Описание процесса очистки данных",
        "Выводы анализа рынка и позиций «Меркур Авто»",
        "Ссылка на код",
        "clean_data.py",
        "autokz2019_clean.csv",
        "39 959",
        "53 875",
        "Volkswagen Group Rus",
    ]
    for phrase in required_phrases:
        assert phrase in text, f"Required phrase missing from report.md: {phrase!r}"

    print(f"[PASS] test_report_completeness ({len(words)} words, all required sections verified)")


def main() -> None:
    test_cleaning_pipeline()
    test_clean_csv_reload()
    test_notebook_structure_and_execution()
    test_report_completeness()
    print("\nALL COURSE PROJECT CHECKS PASSED.")


if __name__ == "__main__":
    main()
