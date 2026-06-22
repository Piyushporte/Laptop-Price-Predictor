from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd


FEATURE_COLUMNS = [
    "Company",
    "TypeName",
    "Inches",
    "ScreenResolution",
    "Cpu",
    "Gpu",
    "OpSys",
    "Ram_GB",
    "Weight_kg",
    "Storage_GB",
    "Storage_Type",
    "Cpu_Brand",
    "Cpu_Tier",
    "Cpu_Generation",
    "Gpu_Brand",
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


def parse_resolution(resolution: str) -> tuple[int, int]:
    match = re.search(r"(\d{3,4})\s*x\s*(\d{3,4})", resolution)
    if match:
        return int(match.group(1)), int(match.group(2))
    fallback = {
        "HD": (1366, 768),
        "Full HD": (1920, 1080),
        "2K": (2560, 1440),
        "QHD": (2560, 1440),
        "4K": (3840, 2160),
        "UHD": (3840, 2160),
    }
    for key, value in fallback.items():
        if key.lower() in resolution.lower():
            return value
    return 1920, 1080


def _cpu_name(cpu_brand: str, cpu_tier: str, generation: int = 12) -> str:
    brand = cpu_brand.strip()
    if brand == "Apple":
        if "Elite" in cpu_tier:
            return "Apple M3 Pro"
        if "High" in cpu_tier:
            return "Apple M3"
        if "Mid" in cpu_tier:
            return "Apple M2"
        return "Apple M1"

    if brand == "AMD":
        tier = "Ryzen 9" if "Elite" in cpu_tier else "Ryzen 7" if "High" in cpu_tier else "Ryzen 5" if "Mid" in cpu_tier else "Ryzen 3"
        return f"AMD {tier} {generation}000U"

    tier = "Core i9" if "Elite" in cpu_tier else "Core i7" if "High" in cpu_tier else "Core i5" if "Mid" in cpu_tier else "Core i3"
    return f"Intel {tier}-{generation}500H"


def _cpu_tier_code(cpu_tier: str) -> str:
    if "Elite" in cpu_tier:
        return "Elite"
    if "High" in cpu_tier:
        return "High"
    if "Mid" in cpu_tier:
        return "Mid"
    return "Entry"


def _gpu_brand(gpu_model: str, gpu_type: str) -> str:
    if gpu_type == "Integrated":
        return "Integrated"
    if "NVIDIA" in gpu_model:
        return "NVIDIA"
    if "AMD" in gpu_model or "Radeon" in gpu_model:
        return "AMD"
    if "Apple" in gpu_model:
        return "Apple"
    return "Dedicated"


def _type_name(company: str, ram_gb: int, gpu_type: str) -> str:
    if company == "Apple":
        return "Ultrabook"
    if gpu_type == "Dedicated" and ram_gb >= 16:
        return "Gaming"
    if ram_gb >= 16:
        return "Workstation"
    return "Notebook"


def transform_user_input(user_input: dict[str, Any], expected_columns: list[str] | None = None) -> pd.DataFrame:
    """Convert Streamlit filter values into the feature format used by training."""
    company_values = user_input.get("Company") or ["Dell"]
    company = company_values[0] if isinstance(company_values, list) else str(company_values)

    ram_gb = int(user_input.get("Ram_GB", 8))
    storage_gb = int(user_input.get("Storage_GB", 512))
    inches = float(user_input.get("Inches", 15.6))
    weight_kg = float(user_input.get("Weight_kg", 1.8))
    storage_type = str(user_input.get("Storage_Type", "SSD"))
    cpu_brand = str(user_input.get("Cpu_Brand", "Intel"))
    cpu_tier_raw = str(user_input.get("Cpu_Tier", "Mid (i5/Ryzen 5)"))
    cpu_tier = _cpu_tier_code(cpu_tier_raw)
    gpu_type = str(user_input.get("Gpu_Type", "Integrated"))
    gpu_models = user_input.get("Gpu_Model") or []
    gpu_model = gpu_models[0] if isinstance(gpu_models, list) and gpu_models else "Integrated Graphics"
    if gpu_type == "Integrated":
        gpu_model = "Integrated Graphics"

    os_value = str(user_input.get("OpSys", "Windows"))
    resolution = str(user_input.get("Resolution", "Full HD (1920x1080)"))
    x_res, y_res = parse_resolution(resolution)
    touchscreen = 1 if str(user_input.get("Touchscreen", "No")) == "Yes" else 0
    ips = 1 if str(user_input.get("IPS", "Yes")) == "Yes" else 0
    ppi = math.sqrt(x_res**2 + y_res**2) / inches if inches > 0 else 0
    screen_area = inches * inches

    row = {
        "Company": company,
        "TypeName": _type_name(company, ram_gb, gpu_type),
        "Inches": inches,
        "ScreenResolution": resolution,
        "Cpu": _cpu_name(cpu_brand, cpu_tier_raw),
        "Gpu": gpu_model,
        "OpSys": os_value,
        "Ram_GB": ram_gb,
        "Weight_kg": weight_kg,
        "Storage_GB": storage_gb,
        "Storage_Type": storage_type,
        "Cpu_Brand": cpu_brand,
        "Cpu_Tier": cpu_tier,
        "Cpu_Generation": 12 if cpu_brand != "Apple" else 3,
        "Gpu_Brand": _gpu_brand(gpu_model, gpu_type),
        "Is_dedicated_gpu": 1 if gpu_type == "Dedicated" else 0,
        "Touchscreen": touchscreen,
        "IPS": ips,
        "X_res": x_res,
        "Y_res": y_res,
        "PPI": ppi,
        "Screen_area": screen_area,
        "Ram_log": math.log1p(ram_gb),
        "Storage_log": math.log1p(storage_gb),
    }

    columns = expected_columns or FEATURE_COLUMNS
    return pd.DataFrame([row]).reindex(columns=columns, fill_value=0)
