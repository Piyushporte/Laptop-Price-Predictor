from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RAW_DATA_PATH = DATA_DIR / "raw_laptops.csv"
RAW_SOURCES_DIR = DATA_DIR / "raw_sources"
CLEANED_DATA_PATH = DATA_DIR / "cleaned_laptops.csv"
USD_TO_INR = float(os.getenv("USD_TO_INR", "83"))
EUR_TO_INR = float(os.getenv("EUR_TO_INR", "90"))
RANDOM_STATE = 42

CATEGORICAL_FEATURES = [
    "Company",
    "TypeName",
    "ScreenResolution",
    "Cpu",
    "Gpu",
    "OpSys",
    "Storage_Type",
    "Cpu_Brand",
    "Cpu_Tier",
    "Gpu_Brand",
]

NUMERIC_FEATURES = [
    "Inches",
    "Ram_GB",
    "Weight_kg",
    "Storage_GB",
    "Cpu_Generation",
    "Is_dedicated_gpu",
    "Touchscreen",
    "IPS",
    "X_res",
    "Y_res",
    "PPI",
    "Screen_area",
    "Ram_log",
    "Storage_log",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "Price_INR"


@dataclass(frozen=True)
class PreprocessingResult:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    cleaned_data: pd.DataFrame


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    source_files = sorted(RAW_SOURCES_DIR.glob("*.csv")) if RAW_SOURCES_DIR.exists() else []
    if source_files:
        frames = []
        for source_file in source_files:
            frame = pd.read_csv(source_file, low_memory=False)
            frame["_source_file"] = source_file.name
            frames.append(frame)
            print(f"Loaded {len(frame):,} rows from {source_file.name}")
        return pd.concat(frames, ignore_index=True, sort=False)

    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Download a laptop price CSV and save it as data/raw_laptops.csv."
        )
    frame = pd.read_csv(path)
    frame["_source_file"] = path.name
    return frame


def _first_existing_column(columns: Iterable[str], candidates: list[str]) -> str | None:
    normalized = {_normalize_column_name(column): column for column in columns}
    for candidate in candidates:
        key = _normalize_column_name(candidate)
        if key in normalized:
            return normalized[key]
    return None


def _normalize_column_name(column: str) -> str:
    return re.sub(r"[^a-z0-9]", "", column.lower())


def _numeric_from_text(value: object, default: float = np.nan) -> float:
    if pd.isna(value):
        return default
    text = str(value).replace(",", "").strip()
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    return float(match.group(1)) if match else default


def _clean_price_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True),
        errors="coerce",
    )


def extract_ram_gb(value: object) -> float:
    return _numeric_from_text(value)


def extract_weight_kg(value: object) -> float:
    weight = _numeric_from_text(value)
    if pd.isna(weight):
        return weight
    return weight / 1000 if weight > 20 else weight


def extract_storage_gb(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).upper().replace(" ", "")
    total = 0.0
    for number, unit in re.findall(r"(\d+(?:\.\d+)?)(TB|GB)", text):
        amount = float(number)
        total += amount * 1024 if unit == "TB" else amount
    if total == 0:
        total = _numeric_from_text(value, default=0)
    return total if total > 0 else np.nan


def extract_storage_type(value: object) -> str:
    text = "" if pd.isna(value) else str(value).upper()
    has_ssd = "SSD" in text or "FLASH" in text
    has_hdd = "HDD" in text
    if has_ssd and has_hdd:
        return "SSD+HDD"
    if has_hdd:
        return "HDD"
    if has_ssd:
        return "SSD"
    return "Unknown"


def _storage_text_from_parts(row: pd.Series) -> str:
    parts: list[str] = []
    primary = row.get("PrimaryStorage")
    primary_type = row.get("PrimaryStorageType", "SSD")
    secondary = row.get("SecondaryStorage")
    secondary_type = row.get("SecondaryStorageType", "HDD")

    if pd.notna(primary) and str(primary).strip() not in ["", "0"]:
        parts.append(f"{primary}GB {primary_type}")
    if pd.notna(secondary) and str(secondary).strip() not in ["", "0", "No"]:
        parts.append(f"{secondary}GB {secondary_type}")

    ssd = row.get("SSD Capacity")
    hdd = row.get("HDD Capacity")
    if pd.notna(ssd) and str(ssd).strip():
        parts.append(f"{ssd} SSD")
    if pd.notna(hdd) and str(hdd).strip():
        parts.append(f"{hdd} HDD")

    storage_gb_ssd = row.get("Storage_GB_SSD")
    if pd.notna(storage_gb_ssd) and str(storage_gb_ssd).strip():
        parts.append(f"{storage_gb_ssd}GB SSD")

    return " + ".join(parts) if parts else np.nan


def _description_value(row: pd.Series) -> str:
    description = row.get("Description")
    name = row.get("Name")
    return " ".join(str(value) for value in [name, description] if pd.notna(value))


def _company_from_description(text: str) -> str:
    known_brands = [
        "Apple",
        "ASUS",
        "Asus",
        "Acer",
        "Dell",
        "HP",
        "Lenovo",
        "MSI",
        "Microsoft",
        "Samsung",
        "Toshiba",
        "Huawei",
        "LG",
        "Razer",
        "Gigabyte",
    ]
    lower_text = text.lower()
    for brand in known_brands:
        if brand.lower() in lower_text:
            return "ASUS" if brand.lower() == "asus" else brand
    return text.split()[0] if text.split() else "Unknown"


def _cpu_from_description(text: str) -> str:
    patterns = [
        r"Intel\s+(?:Core\s+)?i[3579][-\w\s.]*",
        r"AMD\s+Ryzen\s+[3579][-\w\s.]*",
        r"Celeron\s+\w+",
        r"Pentium\s+\w+",
        r"Apple\s+M[123]\w*",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(0).strip(" ,")
    return "Unknown CPU"


def _memory_from_description(text: str) -> str:
    matches = re.findall(r"(\d+(?:\.\d+)?\s*(?:TB|GB)\s*(?:SSD|HDD|Flash|eMMC))", text, flags=re.IGNORECASE)
    return " + ".join(matches) if matches else np.nan


def _column_or_empty(df: pd.DataFrame, column: str) -> pd.Series:
    if column in df.columns:
        return df[column].fillna("").astype(str)
    return pd.Series([""] * len(df), index=df.index)


def _column_is_missing_or_blank(df: pd.DataFrame, column: str) -> bool:
    if column not in df.columns:
        return True
    values = df[column]
    if isinstance(values, pd.DataFrame):
        values = values.iloc[:, 0]
    return values.isna().all() or values.astype(str).str.strip().replace("nan", "").eq("").all()


def extract_cpu_brand(value: object) -> str:
    text = "" if pd.isna(value) else str(value).lower()
    if "apple" in text or re.search(r"\bm[1234]\b", text):
        return "Apple"
    if "amd" in text or "ryzen" in text:
        return "AMD"
    if "intel" in text or "core" in text or "celeron" in text or "pentium" in text:
        return "Intel"
    return "Other"


def extract_cpu_tier(value: object) -> str:
    text = "" if pd.isna(value) else str(value).lower()
    if any(token in text for token in ["i9", "ryzen 9", "m3 max", "m3 pro"]):
        return "Elite"
    if any(token in text for token in ["i7", "ryzen 7", "m2 pro", "m3"]):
        return "High"
    if any(token in text for token in ["i5", "ryzen 5", "m2"]):
        return "Mid"
    return "Entry"


def extract_cpu_generation(value: object) -> float:
    text = "" if pd.isna(value) else str(value)
    if "Apple M3" in text:
        return 3
    if "Apple M2" in text:
        return 2
    if "Apple M1" in text:
        return 1
    intel_match = re.search(r"i[3579][- ]?(\d{2})\d{2,3}", text, flags=re.IGNORECASE)
    if intel_match:
        return float(intel_match.group(1))
    amd_match = re.search(r"Ryzen\s+[3579]\s+(\d)", text, flags=re.IGNORECASE)
    if amd_match:
        return float(amd_match.group(1))
    return np.nan


def extract_gpu_brand(value: object) -> str:
    text = "" if pd.isna(value) else str(value).lower()
    if "nvidia" in text or "geforce" in text or "gtx" in text or "rtx" in text:
        return "NVIDIA"
    if "amd" in text or "radeon" in text:
        return "AMD"
    if "apple" in text:
        return "Apple"
    if "intel" in text or "iris" in text or "uhd" in text:
        return "Intel"
    return "Other"


def is_dedicated_gpu(value: object) -> int:
    text = "" if pd.isna(value) else str(value).lower()
    dedicated_tokens = ["nvidia", "geforce", "gtx", "rtx", "radeon rx", "quadro"]
    integrated_tokens = ["intel", "iris", "uhd", "integrated", "graphics"]
    return int(any(token in text for token in dedicated_tokens) and not all(token in text for token in integrated_tokens))


def extract_resolution(value: object) -> tuple[int, int]:
    text = "" if pd.isna(value) else str(value)
    match = re.search(r"(\d{3,4})\s*x\s*(\d{3,4})", text)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 1920, 1080


def detect_price_column(df: pd.DataFrame) -> tuple[str, float]:
    price_candidates = [
        "Price_INR",
        "PriceOp",
        "Price (Rs)",
        "Price Rs",
        "Price_Rs",
        "Price",
        "price",
        "Price_euros",
        "Price (Euro)",
        "Price (Euro)",
        "Price_Euros",
        "MRP",
    ]
    price_column = None
    for candidate in price_candidates:
        existing = _first_existing_column(df.columns, [candidate])
        if existing is None:
            continue
        valid_values = _clean_price_series(df[existing]).dropna()
        if not valid_values.empty:
            price_column = existing
            break

    if price_column is None:
        raise ValueError("No price column found. Expected one of Price_INR, PriceOp, Price, Price_euros, or MRP.")

    lower = price_column.lower()
    if "inr" in lower or "rs" in lower or "rupee" in lower or "mrp" in lower:
        return price_column, 1.0
    if "euro" in lower or "eur" in lower:
        return price_column, EUR_TO_INR
    if "usd" in lower or price_column == "PriceOp":
        return price_column, USD_TO_INR

    contains_dollar = df[price_column].astype(str).str.contains(r"\$", regex=True, na=False).any()
    if contains_dollar:
        return price_column, USD_TO_INR

    median_price = _clean_price_series(df[price_column]).median()
    if pd.notna(median_price) and median_price < 10000:
        return price_column, USD_TO_INR
    return price_column, 1.0


def enrich_source_specific_columns(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()

    if _column_is_missing_or_blank(enriched, "Cpu"):
        if {"CPU_Company", "CPU_Type"}.issubset(enriched.columns):
            enriched["Cpu"] = (
                enriched["CPU_Company"].fillna("").astype(str)
                + " "
                + enriched["CPU_Type"].fillna("").astype(str)
                + " "
                + _column_or_empty(enriched, "CPU_Frequency (GHz)")
                + "GHz"
            ).str.strip()
        elif {"CPU_company", "CPU_model"}.issubset(enriched.columns):
            enriched["Cpu"] = (
                enriched["CPU_company"].fillna("").astype(str)
                + " "
                + enriched["CPU_model"].fillna("").astype(str)
                + " "
                + _column_or_empty(enriched, "CPU_freq")
                + "GHz"
            ).str.strip()

    if _column_is_missing_or_blank(enriched, "Gpu"):
        if {"GPU_Company", "GPU_Type"}.issubset(enriched.columns):
            enriched["Gpu"] = (enriched["GPU_Company"].fillna("").astype(str) + " " + enriched["GPU_Type"].fillna("").astype(str)).str.strip()
        elif {"GPU_company", "GPU_model"}.issubset(enriched.columns):
            enriched["Gpu"] = (enriched["GPU_company"].fillna("").astype(str) + " " + enriched["GPU_model"].fillna("").astype(str)).str.strip()

    if _column_is_missing_or_blank(enriched, "Memory") and any(
        column in enriched.columns
        for column in ["PrimaryStorage", "SSD Capacity", "HDD Capacity", "Storage_GB_SSD"]
    ):
        enriched["Memory"] = enriched.apply(_storage_text_from_parts, axis=1)

    if _column_is_missing_or_blank(enriched, "ScreenResolution"):
        if "Display Resolution" in enriched.columns:
            enriched["ScreenResolution"] = enriched["Display Resolution"]
        elif {"ScreenW", "ScreenH"}.issubset(enriched.columns):
            enriched["ScreenResolution"] = enriched["ScreenW"].astype(str) + "x" + enriched["ScreenH"].astype(str)

    if "ScreenResolution" in enriched.columns:
        if "Display Type" in enriched.columns:
            enriched["ScreenResolution"] = enriched["Display Type"].fillna("").astype(str) + " " + enriched["ScreenResolution"].fillna("").astype(str)
        if "Display Touchscreen" in enriched.columns:
            enriched.loc[enriched["Display Touchscreen"].astype(str).str.contains("yes", case=False, na=False), "ScreenResolution"] = (
                "Touchscreen " + enriched["ScreenResolution"].fillna("").astype(str)
            )
        if "IPSpanel" in enriched.columns:
            enriched.loc[enriched["IPSpanel"].astype(str).str.contains("yes", case=False, na=False), "ScreenResolution"] = (
                "IPS Panel " + enriched["ScreenResolution"].fillna("").astype(str)
            )

    if "Description" in enriched.columns:
        descriptions = enriched.apply(_description_value, axis=1)
        if _column_is_missing_or_blank(enriched, "Company"):
            enriched["Company"] = descriptions.apply(_company_from_description)
        if _column_is_missing_or_blank(enriched, "TypeName"):
            enriched["TypeName"] = "Notebook"
        if _column_is_missing_or_blank(enriched, "Cpu"):
            enriched["Cpu"] = descriptions.apply(_cpu_from_description)
        if _column_is_missing_or_blank(enriched, "Gpu"):
            enriched["Gpu"] = descriptions.where(descriptions.str.contains("NVIDIA|RTX|GTX|Radeon", case=False, na=False), "Integrated Graphics")
        if _column_is_missing_or_blank(enriched, "Memory"):
            enriched["Memory"] = descriptions.apply(_memory_from_description)
        if _column_is_missing_or_blank(enriched, "Ram"):
            ram_match = descriptions.str.extract(r"(\d+)\s*GB", flags=re.IGNORECASE, expand=False)
            enriched["Ram"] = ram_match.fillna("8") + "GB"
        if _column_is_missing_or_blank(enriched, "OpSys"):
            enriched["OpSys"] = np.where(descriptions.str.contains("Windows", case=False, na=False), "Windows", "Linux")
        if _column_is_missing_or_blank(enriched, "Inches"):
            enriched["Inches"] = descriptions.str.extract(r"(\d+(?:\.\d+)?)\s*\"", expand=False)

    return enriched


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = enrich_source_specific_columns(df)
    normalized = df.copy()
    mappings = {
        "Company": ["Company", "Brand", "Manufacturer"],
        "TypeName": ["TypeName", "Type", "Laptop_Type", "Category"],
        "Inches": ["Inches", "Screen Size", "Screen_Size", "Display_Size", "Display Size", "Screen_Size_cm"],
        "ScreenResolution": ["ScreenResolution", "Screen Resolution", "Resolution"],
        "Cpu": ["Cpu", "CPU", "Processor", "Cpu_Model", "CPU_model"],
        "Gpu": ["Gpu", "GPU", "Graphics", "Gpu_Model", "GPU_model", "Graphic Processor"],
        "OpSys": ["OpSys", "Os", "OS", "Operating System", "Operating_System"],
        "Ram": ["Ram", "RAM", "RAM (GB)", "RAM_GB", "Capacity"],
        "Memory": ["Memory", "Storage", "Hard Disk", "SSD", "SSD Capacity", "Storage_GB_SSD"],
        "Weight": ["Weight", "Weight_kg", "Weight (kg)"],
    }
    for canonical, candidates in mappings.items():
        existing = _first_existing_column(df.columns, candidates)
        if existing and existing != canonical:
            if canonical not in normalized.columns:
                normalized[canonical] = normalized[existing]
            else:
                normalized[canonical] = normalized[canonical].where(normalized[canonical].notna(), normalized[existing])
    for column in ["Company", "TypeName", "ScreenResolution", "Cpu", "Gpu", "OpSys", "Ram", "Memory", "Weight"]:
        if column not in normalized.columns:
            normalized[column] = np.nan
    if "Inches" not in normalized.columns:
        normalized["Inches"] = np.nan
    return normalized


def clean_and_engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    if "_source_file" in raw_df.columns:
        cleaned_frames = []
        for source_file, source_df in raw_df.groupby("_source_file", dropna=False):
            print(f"Preprocessing source: {source_file}")
            source_cleaned = _clean_and_engineer_single_source(source_df.drop(columns=["_source_file"]), str(source_file))
            source_cleaned["_source_file"] = source_file
            cleaned_frames.append(source_cleaned)
        if not cleaned_frames:
            return pd.DataFrame(columns=FEATURE_COLUMNS + [TARGET_COLUMN])
        combined = pd.concat(cleaned_frames, ignore_index=True, sort=False)
        return combined.drop_duplicates(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)

    return _clean_and_engineer_single_source(raw_df, "raw_laptops.csv")


def _clean_and_engineer_single_source(raw_df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    df = normalize_columns(raw_df)
    price_column, multiplier = detect_price_column(df)
    df[TARGET_COLUMN] = _clean_price_series(df[price_column]) * multiplier
    if multiplier == USD_TO_INR:
        print(f"  Converted USD-like prices to INR for {source_name} using rate {USD_TO_INR:g}")
    elif multiplier == EUR_TO_INR:
        print(f"  Converted Euro prices to INR for {source_name} using rate {EUR_TO_INR:g}")
    else:
        print(f"  Kept INR prices for {source_name}")

    df["Company"] = df["Company"].fillna("Unknown").astype(str).str.strip()
    df["TypeName"] = df["TypeName"].fillna("Notebook").astype(str).str.strip()
    df["ScreenResolution"] = df["ScreenResolution"].fillna("Full HD 1920x1080").astype(str).str.strip()
    df["Cpu"] = df["Cpu"].fillna("Unknown CPU").astype(str).str.strip()
    df["Gpu"] = df["Gpu"].fillna("Integrated Graphics").astype(str).str.strip()
    df["OpSys"] = df["OpSys"].fillna("Windows").astype(str).str.strip()
    df["Ram_GB"] = df["Ram"].apply(extract_ram_gb)
    df["Weight_kg"] = df["Weight"].apply(extract_weight_kg)
    df["Storage_GB"] = df["Memory"].apply(extract_storage_gb)
    df["Storage_Type"] = df["Memory"].apply(extract_storage_type)
    df["Cpu_Brand"] = df["Cpu"].apply(extract_cpu_brand)
    df["Cpu_Tier"] = df["Cpu"].apply(extract_cpu_tier)
    df["Cpu_Generation"] = df["Cpu"].apply(extract_cpu_generation)
    df["Gpu_Brand"] = df["Gpu"].apply(extract_gpu_brand)
    df["Is_dedicated_gpu"] = df["Gpu"].apply(is_dedicated_gpu)
    df["Touchscreen"] = df["ScreenResolution"].str.contains("touch", case=False, na=False).astype(int)
    df["IPS"] = df["ScreenResolution"].str.contains("ips", case=False, na=False).astype(int)
    df[["X_res", "Y_res"]] = df["ScreenResolution"].apply(lambda value: pd.Series(extract_resolution(value)))
    df["Inches"] = df["Inches"].apply(_numeric_from_text)
    median_inches = df["Inches"].median()
    if pd.notna(median_inches) and median_inches > 25:
        df["Inches"] = df["Inches"] / 2.54

    numeric_defaults = {
        "Inches": df["Inches"].median(),
        "Ram_GB": df["Ram_GB"].median(),
        "Weight_kg": df["Weight_kg"].median(),
        "Storage_GB": df["Storage_GB"].median(),
        "Cpu_Generation": df["Cpu_Generation"].median(),
    }
    for column, fallback in numeric_defaults.items():
        fallback_value = fallback if pd.notna(fallback) else 0
        df[column] = df[column].fillna(fallback_value)

    df["PPI"] = np.sqrt(df["X_res"] ** 2 + df["Y_res"] ** 2) / df["Inches"].replace(0, np.nan)
    df["PPI"] = df["PPI"].replace([np.inf, -np.inf], np.nan).fillna(df["PPI"].median())
    df["Screen_area"] = df["Inches"].apply(lambda inches: math.pow(inches, 2) if pd.notna(inches) else 0)
    df["Ram_log"] = np.log1p(df["Ram_GB"].clip(lower=0))
    df["Storage_log"] = np.log1p(df["Storage_GB"].clip(lower=0))
    df = df.dropna(subset=[TARGET_COLUMN])
    df = df[df[TARGET_COLUMN] > 0].copy()

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].fillna("Unknown").astype(str)
    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    ordered_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    extra_columns = [column for column in df.columns if column not in ordered_columns]
    return df[ordered_columns + extra_columns]


def create_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def run_preprocessing(
    raw_path: Path = RAW_DATA_PATH,
    cleaned_path: Path = CLEANED_DATA_PATH,
    test_size: float = 0.2,
) -> PreprocessingResult:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(raw_path)
    cleaned_df = clean_and_engineer_features(raw_df)
    if cleaned_df.empty:
        raise ValueError("Preprocessing produced no rows. Check the input CSV and price column values.")

    cleaned_df.to_csv(cleaned_path, index=False)
    X = cleaned_df[FEATURE_COLUMNS]
    y = cleaned_df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )
    preprocessor = create_preprocessor()
    preprocessor.fit(X_train)

    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")
    joblib.dump(FEATURE_COLUMNS, MODELS_DIR / "columns.pkl")

    print("Preprocessing summary")
    print(f"Raw rows: {len(raw_df):,}")
    print(f"Cleaned rows: {len(cleaned_df):,}")
    print(f"Training rows: {len(X_train):,}")
    print(f"Test rows: {len(X_test):,}")
    print(f"Feature columns: {len(FEATURE_COLUMNS)}")
    print(f"Price range INR: {y.min():,.0f} - {y.max():,.0f}")
    print(f"Cleaned dataset saved to: {cleaned_path}")
    print(f"Preprocessor saved to: {MODELS_DIR / 'preprocessor.pkl'}")

    return PreprocessingResult(X_train, X_test, y_train, y_test, preprocessor, cleaned_df)


if __name__ == "__main__":
    run_preprocessing()
