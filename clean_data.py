"""Data cleaning pipeline for Kazakhstan 2019 car sales (autokz2019.csv).

Author: Фёдор Симонов
Usage:
    uv run python clean_data.py --input autokz2019.csv --output autokz2019_clean.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 7 columns to remove per project specification
DROP_COLUMNS = [
    "Наименование дилерского центра",  # Дилер
    "Форма расчета",                   # Тип платежа
    "Сегмент",                         # Сегмент (дублирует/менее структурирован, чем Сегментация 2013)
    "Сегментация Eng",                 # Сегмент ЕПР
    "Локализация производства",        # Локализация
    "Тип клиента",                     # Тип клиента
    "Модификация",                     # Модификация
]

RENAME_COLUMNS = {
    "Год": "year",
    "Месяц": "month",
    "Компания": "company",
    "Бренд": "brand",
    "Модель": "model",
    "Год выпуска": "manufacture_year",
    "Страна-производитель": "country",
    "Вид топлива": "fuel_type",
    "Объём двиг, л,": "engine_volume",
    "Коробка передач": "transmission",
    "Тип привода": "drive_type",
    "Регион": "region",
    "Количество": "quantity",
    "Цена, USD": "price_usd",
    "Продажа, USD": "total_sales_usd",
    "Область": "oblast",
    "Сегментация 2013": "segment_2013",
    "Класс 2013": "class_2013",
}

FINAL_COLUMN_ORDER = [
    "sale_date",
    "company",
    "brand",
    "model",
    "manufacture_year",
    "country",
    "fuel_type",
    "engine_volume",
    "transmission",
    "drive_type",
    "region",
    "oblast",
    "segment_2013",
    "class_2013",
    "quantity",
    "price_usd",
    "total_sales_usd",
]

COUNTRY_ALPHA3 = {
    "Республика Казахстан": "KAZ",
    "Российская Федерация": "RUS",
    "Япония": "JPN",
    "Турция": "TUR",
    "Таиланд": "THA",
    "США": "USA",
    "Германия": "DEU",
    "UK": "GBR",
    "Китай": "CHN",
    "Узбекистан": "UZB",
    "Австрия": "AUT",
    "Швеция": "SWE",
    "Корея": "KOR",
    "Нидерланды": "NLD",
    "Испания": "ESP",
    "Польша": "POL",
    "Бельгия": "BEL",
    "Венгрия": "HUN",
    "Белоруссия": "BLR",
}

MONTH_RU_TO_NUM = {
    "Январь": 1,
    "Февраль": 2,
    "Март": 3,
    "Апрель": 4,
    "Май": 5,
    "Июнь": 6,
    "Июль": 7,
    "Август": 8,
    "Сентябрь": 9,
    "Октябрь": 10,
    "Ноябрь": 11,
    "Декабрь": 12,
}

FUEL_MAP = {
    "бензин": "F",
    "дизель": "D",
    "электричество": "E",
    "электро": "E",
    "гибрид": "HYB",
}

DRIVE_MAP = {
    "4wd": "4WD",
    "4 wd": "4WD",
    "awd": "4WD",
    "полный": "4WD",
    "quattro": "4WD",
    "4motion": "4WD",
    "4x4": "4WD",
    "fwd": "FWD",
    "ff": "FWD",
    "передний": "FWD",
    "передний (ff)": "FWD",
    "rwd": "RWD",
    "задний": "RWD",
    "2wd": "2WD",
    "2 wd": "2WD",
    "4x2": "2WD",
    "4x2.2": "2WD",  # опечатка для автобусов Daewoo (4x2)
    "0": np.nan,
    "#н/д": np.nan,
    "астана": np.nan,
}

COMPANY_MAP = {
    "Mercur Autos": "Mercur Auto",
    "Ravon Motors Kazakstan": "Равон Моторс Казахстан",
    "MMC RUS": "ММС Рус",
    "Автокапитал": "Autokapital",
    "Каспиан Моторс": "Caspian Motors",
    "Hino Motors": "Хино Моторс Казахстан",
}

CATEGORY_COLUMNS = [
    "fuel_type",
    "transmission",
    "drive_type",
    "segment_2013",
    "class_2013",
]


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load raw Kazakhstan 2019 auto sales CSV with correct separator and decimal."""
    return pd.read_csv(path, sep=";", decimal=",", low_memory=False)


def inspect_mercur_dealer_reporting_shift(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Mercur Auto dealership sales split across Company labels before dropping dealer col."""
    mask = raw_df["Наименование дилерского центра"].astype(str).str.contains(
        "Mercur|Меркур", case=False, na=False
    )
    return (
        raw_df.loc[mask]
        .groupby(["Компания", "Бренд", "Наименование дилерского центра"], as_index=False)
        .agg(
            rows=("Количество", "count"),
            units=("Количество", "sum"),
            revenue_usd=("Продажа, USD", "sum"),
        )
        .sort_values(["Компания", "units"], ascending=[True, False])
        .reset_index(drop=True)
    )


def _normalize_drive(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    key = str(value).strip().lower().replace("х", "x")
    if key not in DRIVE_MAP:
        raise ValueError(f"Unmapped drive_type value: {value!r}")
    return DRIVE_MAP[key]


def _normalize_transmission(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    raw = str(value).strip()
    low = raw.lower()
    # Garbage / non-transmission placeholders
    if low in {"#н/д", "0", "tdi"}:
        return np.nan

    # Normalize Cyrillic lookalikes in short transmission codes (А→A, М→M, Т→T)
    lat = low.replace("а", "a").replace("м", "m").replace("т", "t")

    # Manual transmissions
    manual_exact = {"mt", "m/t", "мех.", "мкп", "мкпп", "5m", "6m/t"}
    if lat in manual_exact or re.fullmatch(r"\d*\s*m/?t?", lat) or "мех" in low or "мкп" in low:
        return "Механика"

    # Automatic, CVT, AMT (robot), DSG/DCT, Tiptronic/Steptronic/PDK, EV reducer, Porsche '8'
    auto_tokens = (
        "at",
        "a/t",
        "акп",
        "cvt",
        "вари",
        "amt",
        "dsg",
        "dct",
        "tronic",
        "pdk",
        "powershift",
        "редуктор",
    )
    if any(tok in lat or tok in low for tok in auto_tokens) or lat in {"6a", "8a", "8"}:
        return "Автомат"

    raise ValueError(f"Unmapped transmission value: {value!r}")


def _parse_engine_volume(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    low = s.lower()
    if low in {"#н/д", "0"} or "л.с." in low or "kwh" in low:
        return np.nan
    s = s.replace(",", ".")
    match = re.match(r"^(\d+(?:\.\d+)?)", s)
    if not match:
        raise ValueError(f"Could not parse engine_volume value: {value!r}")
    val = float(match.group(1))
    return np.nan if val == 0.0 else round(val, 3)


def _format_title_case(series: pd.Series) -> pd.Series:
    """Format Russian region/oblast names so every word starts with a capital letter."""
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.replace(r"^(г\.)(\S)", r"\1 \2", regex=True, flags=re.IGNORECASE)
        .str.title()
    )


def clean_autokz_data(
    raw_df: pd.DataFrame,
    *,
    drop_exact_duplicates: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full Kazakhstan 2019 auto sales cleaning pipeline.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw dataframe read via `load_raw_data()`.
    drop_exact_duplicates : bool, default False
        Whether to drop exact repeated rows. Defaults to False because the source
        table has no transaction ID, VIN, or day-of-month and records 93.1% of
        vehicle sales as individual rows (`quantity == 1`). Dropping identical
        rows would discard ~47-59% of genuine retail sales.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Cleaned dataframe with target dtypes and a structured cleaning audit log.
    """
    audit: dict[str, Any] = {
        "raw_rows": int(len(raw_df)),
        "raw_cols": int(raw_df.shape[1]),
        "raw_exact_duplicate_rows": int(raw_df.duplicated().sum()),
    }

    df = raw_df.copy()

    # 1. Remove fully empty rows
    empty_rows = int(df.isna().all(axis=1).sum())
    df = df.dropna(how="all")
    audit["empty_rows_dropped"] = empty_rows

    # Optional strict deduplication (disabled by default to preserve 1-car transaction rows)
    if drop_exact_duplicates:
        before_dup = len(df)
        df = df.drop_duplicates()
        audit["exact_duplicates_dropped"] = before_dup - len(df)
    else:
        audit["exact_duplicates_dropped"] = 0

    # 2. Drop non-analytical / sparse columns and rename to English snake_case
    existing_drop_cols = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=existing_drop_cols).rename(columns=RENAME_COLUMNS)
    audit["dropped_columns"] = existing_drop_cols

    # Strip outer whitespace from string columns
    for col in ("company", "brand", "model", "country", "segment_2013", "class_2013"):
        df[col] = df[col].astype(str).str.strip()

    # 3. Fix column-shifted Renault rows (37 rows) and UAZ fuel='0' (3 rows)
    shifted_renault_mask = df["fuel_type"].isin(["1,6", "2"])
    audit["shifted_renault_rows_fixed"] = int(shifted_renault_mask.sum())
    if shifted_renault_mask.any():
        shifted_engine = df.loc[shifted_renault_mask, "fuel_type"].copy()
        shifted_trans = df.loc[shifted_renault_mask, "engine_volume"].copy()
        df.loc[shifted_renault_mask, "engine_volume"] = shifted_engine
        df.loc[shifted_renault_mask, "transmission"] = shifted_trans
        df.loc[shifted_renault_mask, "fuel_type"] = "Бензин"

    uaz_zero_fuel_mask = (df["brand"] == "UAZ") & (df["fuel_type"].astype(str).str.strip() == "0")
    audit["uaz_zero_fuel_fixed"] = int(uaz_zero_fuel_mask.sum())
    df.loc[uaz_zero_fuel_mask, "fuel_type"] = "Бензин"

    # Hyundai Tucson 2,0 CRDI is a diesel engine mislabeled as petrol (3 rows)
    crdi_diesel_mask = df["engine_volume"].astype(str).str.contains("CRDI", case=False, na=False)
    audit["crdi_fuel_corrected"] = int(
        (crdi_diesel_mask & (df["fuel_type"].astype(str).str.strip().str.lower() == "бензин")).sum()
    )
    df.loc[crdi_diesel_mask, "fuel_type"] = "Дизель"

    # 4. Country -> ISO 3166-1 ALPHA-3
    unmapped_countries = sorted(set(df["country"].dropna().unique()) - set(COUNTRY_ALPHA3))
    if unmapped_countries:
        raise ValueError(f"Unmapped countries found: {unmapped_countries}")
    df["country"] = df["country"].map(COUNTRY_ALPHA3)

    # 5. Fuel type -> F, D, E, HYB
    fuel_clean = df["fuel_type"].where(df["fuel_type"].isna(), df["fuel_type"].astype(str).str.strip().str.lower())
    unmapped_fuels = sorted(set(fuel_clean.dropna().unique()) - set(FUEL_MAP))
    if unmapped_fuels:
        raise ValueError(f"Unmapped fuel types found: {unmapped_fuels}")
    df["fuel_type"] = fuel_clean.map(FUEL_MAP)

    # 6. Drive type -> 4WD, FWD, RWD, 2WD (garbage -> NaN)
    df["drive_type"] = df["drive_type"].apply(_normalize_drive)

    # 7. Numeric columns & anomaly filtering
    # 7a. Manufacture year (strip non-breaking spaces such as '2\xa0019')
    df["manufacture_year"] = (
        df["manufacture_year"]
        .where(df["manufacture_year"].isna(), df["manufacture_year"].astype(str).str.replace(r"[\s\xa0]+", "", regex=True))
    )
    df["manufacture_year"] = pd.to_numeric(df["manufacture_year"], errors="coerce").astype("Int64")

    # 7b. Quantity, unit price, total sales
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["price_usd"] = pd.to_numeric(df["price_usd"], errors="coerce")
    df["total_sales_usd"] = pd.to_numeric(df["total_sales_usd"], errors="coerce")

    na_qty_mask = df["quantity"].isna()
    return_mask = df["quantity"] <= 0
    audit["missing_quantity_rows_dropped"] = int(na_qty_mask.sum())
    audit["return_rows_dropped"] = int(return_mask.sum())
    audit["wholesale_orders_ge_30"] = int((df["quantity"] >= 30).sum())

    df = df.loc[~(na_qty_mask | return_mask)].copy()
    df["quantity"] = df["quantity"].round().astype("int64")
    df["price_usd"] = df["price_usd"].round(2).astype("float64")
    df["total_sales_usd"] = df["total_sales_usd"].round(2).astype("float64")

    # Verify arithmetic consistency between price_usd * quantity and total_sales_usd
    max_diff = float((df["price_usd"] * df["quantity"] - df["total_sales_usd"]).abs().max())
    audit["max_price_qty_total_diff_usd"] = round(max_diff, 4)

    # 8. Sale date (last day of month from year + month)
    month_num = df["month"].astype(str).str.strip().map(MONTH_RU_TO_NUM)
    if month_num.isna().any():
        bad_months = df.loc[month_num.isna(), "month"].unique().tolist()
        raise ValueError(f"Unmapped month names: {bad_months}")
    df["sale_date"] = (
        pd.to_datetime(
            {"year": df["year"].astype(int), "month": month_num.astype(int), "day": 1}
        )
        + pd.offsets.MonthEnd(0)
    )
    df = df.drop(columns=["year", "month"])

    # 9. Company name deduplication
    audit["companies_before"] = int(raw_df["Компания"].nunique())
    df["company"] = df["company"].replace(COMPANY_MAP)
    audit["companies_after"] = int(df["company"].nunique())

    # 10. Engine volume parsing & domain anomaly correction
    ev_mask = df["engine_volume"].astype(str).str.contains(r"л\.с\.|kwh", case=False, na=False)
    audit["ev_engine_volume_set_nan"] = int(ev_mask.sum())
    df["engine_volume"] = df["engine_volume"].apply(_parse_engine_volume).astype("float64")

    # Chevrolet Niva: 25 Excel auto-fill rows (2.7 .. 26.7) -> 1.7 L
    niva_anom = (df["brand"] == "Chevrolet") & (df["model"] == "Niva") & (df["engine_volume"] > 1.7)
    audit["chevrolet_niva_anomalies_fixed"] = int(niva_anom.sum())
    df.loc[niva_anom, "engine_volume"] = 1.7

    # Volkswagen Polo (Mercur Auto 110 hp MPI): 8.7 -> 1.6 L
    polo_anom = (df["brand"] == "Volkswagen") & (df["model"] == "Polo") & (df["engine_volume"] > 2.5)
    audit["vw_polo_anomalies_fixed"] = int(polo_anom.sum())
    df.loc[polo_anom, "engine_volume"] = 1.6

    # Isuzu NMR85H light truck: 8.7 -> 3.0 L (matches all other Isuzu NMR records)
    isuzu_anom = (df["brand"] == "Isuzu") & (df["model"] == "NMR") & (df["engine_volume"] > 5.0)
    audit["isuzu_nmr_anomalies_fixed"] = int(isuzu_anom.sum())
    df.loc[isuzu_anom, "engine_volume"] = 3.0

    # 11. Region & Oblast Title Case formatting
    df["region"] = _format_title_case(df["region"])
    df["oblast"] = _format_title_case(df["oblast"])

    # 12. Transmission simplified to 2 categories: Автомат / Механика
    df["transmission"] = df["transmission"].apply(_normalize_transmission)

    # 13. Final dtypes & column order
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    for col in CATEGORY_COLUMNS:
        df[col] = df[col].astype("category")

    df = df[FINAL_COLUMN_ORDER].reset_index(drop=True)

    audit["clean_rows"] = int(len(df))
    audit["clean_cols"] = int(df.shape[1])
    audit["total_units"] = int(df["quantity"].sum())
    audit["total_sales_usd"] = round(float(df["total_sales_usd"].sum()), 2)

    return df, audit


def save_clean_data(df: pd.DataFrame, output_path: str | Path) -> None:
    """Save cleaned dataset as BI-ready UTF-8 CSV (comma-separated, ISO dates)."""
    df.to_csv(output_path, index=False, encoding="utf-8", date_format="%Y-%m-%d")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean raw Kazakhstan 2019 car sales dataset (autokz2019.csv)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "autokz2019.csv",
        help="Path to raw autokz2019.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "autokz2019_clean.csv",
        help="Path to write cleaned CSV file",
    )
    args = parser.parse_args()

    raw_df = load_raw_data(args.input)
    clean_df, audit = clean_autokz_data(raw_df)
    save_clean_data(clean_df, args.output)

    print("Cleaning completed successfully:")
    for key, value in audit.items():
        print(f"  • {key}: {value}")
    print(f"Saved cleaned dataset to: {args.output}")


if __name__ == "__main__":
    main()
