from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from utils.loading import load_column_names, load_dataset, load_metrics, load_model, load_preprocessor
from utils.preprocessing import transform_user_input


load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
DISCLAIMER = (
    "⚠️ Note: Prices vary due to tariffs, inflation, currency fluctuations, regional pricing, "
    "and sales. This predicts base MSRP, not real-time market prices."
)

BRANDS = ["Apple", "ASUS", "Acer", "Dell", "HP", "Lenovo", "MSI", "Microsoft", "Samsung", "Toshiba", "Huawei", "LG", "Razer", "Gigabyte", "Predator"]
GPU_OPTIONS = [
    "NVIDIA GTX 1050",
    "NVIDIA GTX 1050Ti",
    "NVIDIA GTX 1060",
    "NVIDIA GTX 1070",
    "NVIDIA GTX 1650",
    "NVIDIA GTX 1660Ti",
    "NVIDIA RTX 2060",
    "NVIDIA RTX 2070",
    "NVIDIA RTX 2080",
    "NVIDIA RTX 3050",
    "NVIDIA RTX 3060",
    "NVIDIA RTX 3070",
    "NVIDIA RTX 3080",
    "NVIDIA RTX 4050",
    "NVIDIA RTX 4060",
    "NVIDIA RTX 4070",
    "AMD Radeon RX 580",
    "AMD Radeon RX 5500M",
    "AMD Radeon RX 5600M",
    "AMD Radeon RX 6600M",
    "AMD Radeon RX 6700M",
    "Apple M1",
    "Apple M2",
    "Apple M3",
]


def format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


@st.cache_resource(show_spinner=False)
def get_artifacts() -> tuple[Any | None, Any | None, list[str], dict[str, Any], str | None]:
    try:
        model = load_model()
        preprocessor = load_preprocessor()
        columns = load_column_names()
        metrics = load_metrics()
        return model, preprocessor, columns, metrics, None
    except FileNotFoundError as exc:
        return None, None, [], {}, str(exc)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    try:
        return load_dataset(prefer_cleaned=True)
    except FileNotFoundError:
        return pd.DataFrame()


def build_sidebar() -> dict[str, Any]:
    st.sidebar.header("Filters")
    company = st.sidebar.multiselect("Company/Brand", BRANDS, default=["Dell"])
    inches = st.sidebar.slider("Screen Size (inches)", 11.6, 17.3, 15.6, 0.1)
    ram_gb = st.sidebar.selectbox("RAM (GB)", [4, 8, 16, 32, 64], index=1)
    storage_type = st.sidebar.selectbox("Storage Type", ["SSD", "HDD", "SSD+HDD"], index=0)
    storage_gb = st.sidebar.selectbox("Storage Capacity", [128, 256, 512, 1024, 2048], index=2)
    cpu_brand = st.sidebar.selectbox("CPU Brand", ["Intel", "AMD", "Apple"], index=0)
    cpu_tier = st.sidebar.selectbox(
        "CPU Tier",
        ["Entry (i3/Ryzen 3)", "Mid (i5/Ryzen 5)", "High (i7/Ryzen 7)", "Elite (i9/Ryzen 9)"],
        index=1,
    )
    gpu_type = st.sidebar.selectbox("GPU Type", ["Integrated", "Dedicated"], index=0)
    gpu_model = st.sidebar.multiselect("GPU Model", GPU_OPTIONS, default=[] if gpu_type == "Integrated" else ["NVIDIA RTX 3060"])
    operating_system = st.sidebar.selectbox("Operating System", ["Windows", "macOS", "Chrome OS", "Linux"], index=0)
    weight_kg = st.sidebar.slider("Weight (kg)", 0.9, 3.0, 1.8, 0.1)
    price_range = st.sidebar.slider("Price Range (₹)", 20000, 600000, (40000, 300000), 5000)
    resolution = st.sidebar.selectbox(
        "Resolution",
        ["HD (1366x768)", "Full HD (1920x1080)", "2K/QHD (2560x1440)", "4K/UHD (3840x2160)"],
        index=1,
    )
    touchscreen = st.sidebar.selectbox("Touch Screen", ["Yes", "No"], index=1)
    ips = st.sidebar.selectbox("IPS Panel", ["Yes", "No"], index=0)

    return {
        "Company": company,
        "Inches": inches,
        "Ram_GB": ram_gb,
        "Storage_Type": storage_type,
        "Storage_GB": storage_gb,
        "Cpu_Brand": cpu_brand,
        "Cpu_Tier": cpu_tier,
        "Gpu_Type": gpu_type,
        "Gpu_Model": gpu_model,
        "OpSys": operating_system,
        "Weight_kg": weight_kg,
        "Price_Range": price_range,
        "Resolution": resolution,
        "Touchscreen": touchscreen,
        "IPS": ips,
    }


def filter_dataset(df: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    if df.empty:
        return df
    filtered = df.copy()
    if "Company" in filtered.columns and filters["Company"]:
        filtered = filtered[filtered["Company"].isin(filters["Company"])]
    if "Inches" in filtered.columns:
        filtered = filtered[filtered["Inches"].between(filters["Inches"] - 1.0, filters["Inches"] + 1.0)]
    if "Ram_GB" in filtered.columns:
        filtered = filtered[filtered["Ram_GB"] == filters["Ram_GB"]]
    if "Storage_GB" in filtered.columns:
        filtered = filtered[filtered["Storage_GB"].between(filters["Storage_GB"] * 0.5, filters["Storage_GB"] * 1.5)]
    if "Storage_Type" in filtered.columns:
        filtered = filtered[filtered["Storage_Type"].astype(str).str.contains(filters["Storage_Type"].replace("+", r"\+"), case=False, regex=True)]
    if "Cpu_Brand" in filtered.columns:
        filtered = filtered[filtered["Cpu_Brand"] == filters["Cpu_Brand"]]
    if "Gpu_Brand" in filtered.columns and filters["Gpu_Type"] == "Dedicated":
        filtered = filtered[filtered["Is_dedicated_gpu"] == 1]
    if "OpSys" in filtered.columns:
        filtered = filtered[filtered["OpSys"].astype(str).str.contains(filters["OpSys"].split()[0], case=False, na=False)]
    if "Weight_kg" in filtered.columns:
        filtered = filtered[filtered["Weight_kg"].between(filters["Weight_kg"] - 0.5, filters["Weight_kg"] + 0.5)]
    if "Price_INR" in filtered.columns:
        low, high = filters["Price_Range"]
        filtered = filtered[filtered["Price_INR"].between(low, high)]
    return filtered


def show_prediction(filters: dict[str, Any], model: Any | None, preprocessor: Any | None, columns: list[str], artifact_error: str | None) -> None:
    if st.button("Predict Price", type="primary", use_container_width=True):
        if model is None or preprocessor is None:
            st.error(artifact_error or "Model artifacts are missing. Run `python train_model.py` first.")
            return
        if not filters["Company"]:
            st.warning("Select at least one brand to predict a price.")
            return

        features = transform_user_input(filters, expected_columns=columns)
        transformed = preprocessor.transform(features)
        prediction = float(model.predict(transformed)[0])
        lower = prediction * 0.85
        upper = prediction * 1.15

        st.markdown(
            f"""
            <div class="prediction-box">
                <div class="prediction-label">Predicted Base MSRP</div>
                <div class="prediction-price">{format_inr(prediction)}</div>
                <div class="prediction-range">Expected Range: {format_inr(lower)} - {format_inr(upper)} (±15%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info("Typical Market Range: retail prices can move sharply during sale events, product refreshes, import-duty changes, and currency swings.")


def show_dataset_stats(df: pd.DataFrame) -> None:
    st.subheader("Dataset Statistics")
    if df.empty or "Price_INR" not in df.columns:
        st.warning("Dataset statistics are unavailable until data is loaded and preprocessed.")
        return
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Laptops", f"{len(df):,}")
    col2.metric("Price Range", f"{format_inr(float(df['Price_INR'].min()))} - {format_inr(float(df['Price_INR'].max()))}")
    col3.metric("Average Price", format_inr(float(df["Price_INR"].mean())))


def show_metrics(metrics: dict[str, Any]) -> None:
    st.subheader("Model Performance")
    best_model = metrics.get("best_model")
    models = metrics.get("models", {})
    if not best_model or best_model not in models:
        st.warning("Model metrics will appear after running `python train_model.py`.")
        return
    best_metrics = models[best_model]["metrics"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Best Model", best_model)
    col2.metric("R² Score", f"{best_metrics['r2']:.3f}")
    col3.metric("RMSE", format_inr(float(best_metrics["rmse"])))
    st.metric("MAE", format_inr(float(best_metrics["mae"])))


def show_feature_importance() -> None:
    st.subheader("Feature Importance")
    plot_path = MODELS_DIR / "feature_importance.png"
    if plot_path.exists():
        st.image(str(plot_path), use_column_width=True)
    else:
        st.warning("Feature importance chart will appear after model training.")


def main() -> None:
    st.set_page_config(page_title="Laptop Price Prediction", page_icon="💻", layout="wide")
    st.markdown(
        """
        <style>
        .main .block-container {padding-top: 2rem; max-width: 1180px;}
        .disclaimer {background: #fff7ed; border: 1px solid #fdba74; padding: 0.85rem 1rem; border-radius: 8px; color: #7c2d12; font-weight: 600;}
        .prediction-box {background: #eef6ff; border: 1px solid #93c5fd; padding: 1rem 1.2rem; border-radius: 8px; margin: 1rem 0;}
        .prediction-label {font-size: 0.95rem; color: #1e3a8a; font-weight: 700;}
        .prediction-price {font-size: 2.6rem; color: #0f172a; font-weight: 800; line-height: 1.1; margin-top: 0.3rem;}
        .prediction-range {font-size: 1rem; color: #334155; margin-top: 0.45rem;}
        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    filters = build_sidebar()
    model, preprocessor, columns, metrics, artifact_error = get_artifacts()
    dataset = get_dataset()
    filtered = filter_dataset(dataset, filters)

    st.title("Laptop Price Prediction")
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
    st.caption("Imported USD prices are converted to INR at ₹83 per $1, and Euro prices at ₹90 per €1 during preprocessing.")

    left, right = st.columns([1.2, 0.8])
    with left:
        show_prediction(filters, model, preprocessor, columns, artifact_error)
        show_dataset_stats(dataset)
        show_metrics(metrics)
    with right:
        show_feature_importance()

    st.subheader("Filtered Laptop Data")
    if filtered.empty:
        st.warning("No laptops match the selected filters. Broaden the filters or preprocess a larger dataset.")
    else:
        display_columns = [column for column in ["Company", "TypeName", "Inches", "Ram_GB", "Storage_GB", "Storage_Type", "Cpu_Brand", "Gpu_Brand", "OpSys", "Weight_kg", "Price_INR"] if column in filtered.columns]
        st.dataframe(filtered[display_columns].reset_index(drop=True), use_container_width=True, height=360)
        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("Download filtered data as CSV", csv, "filtered_laptops.csv", "text/csv", use_container_width=True)

    last_updated = os.getenv("LAST_UPDATED") or date.today().isoformat()
    st.caption(
        f"Last updated: {last_updated}. Data source: Kaggle Laptop Price datasets. "
        "Predictions estimate base MSRP only and do not include live marketplace discounts, tariffs, duties, or currency movement."
    )


if __name__ == "__main__":
    main()
