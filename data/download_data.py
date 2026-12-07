"""Download and clean the UCI Online Shoppers Purchasing Intention Dataset (ID 468).

Source:
    Sakar, C.O., Polat, S.O., Katircioglu, M., & Kastro, Y. (2019).
    "Real-time prediction of online shoppers' purchasing intention using
    multilayer perceptron and LSTM recurrent neural networks",
    Neural Computing and Applications, 31(10), 6893-6908.
    UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/468

Usage:
    uv run python data/download_data.py
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/468/"
    "online+shoppers+purchasing+intention+dataset.zip"
)

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
ZIP_PATH = RAW_DIR / "online_shoppers_intention.zip"
CLEAN_CSV_PATH = DATA_DIR / "online_shoppers_clean.csv"
SUMMARY_PATH = DATA_DIR / "dataset_summary.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def download_archive(url: str = DATASET_URL, dest: Path = ZIP_PATH) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[cache] Archive already exists at {dest}")
        return dest

    print(f"[download] Fetching {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "ml-zoomcamp-capstone2/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = resp.read()

    dest.write_bytes(payload)
    print(f"[download] Saved {len(payload):,} bytes (sha256={sha256_bytes(payload)[:16]}...)")
    return dest


def normalize_column_name(col: str) -> str:
    """Convert MixedCase column names to clean snake_case."""
    out = []
    for idx, ch in enumerate(col):
        if ch.isupper() and idx > 0 and (col[idx - 1].islower() or (idx + 1 < len(col) and col[idx + 1].islower())):
            out.append("_")
        out.append(ch.lower())
    return "".join(out).replace("__", "_")


def build_clean_dataset(zip_path: Path = ZIP_PATH) -> dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError(f"No CSV file found inside {zip_path}: {zf.namelist()}")
        member = csv_members[0]
        raw_bytes = zf.read(member)

    df_raw = pd.read_csv(io.BytesIO(raw_bytes))
    n_raw = len(df_raw)
    missing_raw = int(df_raw.isna().sum().sum())

    # Normalize column names to clean snake_case
    df_raw.columns = [normalize_column_name(c) for c in df_raw.columns]

    # Audit exact duplicates & feature-identical label conflicts
    n_exact_dups = int(df_raw.duplicated().sum())
    feature_cols = [c for c in df_raw.columns if c != "revenue"]
    n_feature_dups = int(df_raw.duplicated(subset=feature_cols).sum())
    n_conflicts = int((df_raw.groupby(feature_cols, dropna=False)["revenue"].nunique() > 1).sum())

    # Deduplicate exact identical session rows BEFORE splitting to prevent train/val/test leakage
    df_clean = df_raw.drop_duplicates().reset_index(drop=True)

    # Standardize boolean/categorical types cleanly
    df_clean["weekend"] = df_clean["weekend"].astype(int)
    df_clean["revenue"] = df_clean["revenue"].astype(int)
    df_clean["month"] = df_clean["month"].astype(str).str.strip()
    df_clean["visitor_type"] = df_clean["visitor_type"].astype(str).str.strip()

    # Keep categorical codes as clear strings so encoders treat them as nominal categories (not ordinal!)
    for code_col in ["operating_systems", "browser", "region", "traffic_type"]:
        df_clean[code_col] = df_clean[code_col].astype(int)

    df_clean.to_csv(CLEAN_CSV_PATH, index=False, encoding="utf-8")
    print(f"[write] Clean dataset -> {CLEAN_CSV_PATH} ({len(df_clean):,} rows, {df_clean.shape[1]} cols)")

    summary = {
        "source_url": DATASET_URL,
        "archive_member": member,
        "archive_sha256": sha256_bytes(zip_path.read_bytes()),
        "raw_rows": n_raw,
        "missing_values_raw": missing_raw,
        "exact_duplicate_rows": n_exact_dups,
        "feature_duplicate_rows": n_feature_dups,
        "label_conflicts_on_identical_features": n_conflicts,
        "clean_rows": len(df_clean),
        "columns": list(df_clean.columns),
        "target_distribution": {
            "no_purchase_0": int((df_clean["revenue"] == 0).sum()),
            "purchase_1": int((df_clean["revenue"] == 1).sum()),
            "positive_rate": round(float(df_clean["revenue"].mean()), 4),
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[write] Summary metadata -> {SUMMARY_PATH}")
    return summary


def main() -> None:
    zip_path = download_archive()
    summary = build_clean_dataset(zip_path)
    print("\n=== UCI Online Shoppers Dataset Summary ===")
    print(f"  Raw rows            : {summary['raw_rows']:,}")
    print(f"  Missing values      : {summary['missing_values_raw']}")
    print(f"  Exact duplicates    : {summary['exact_duplicate_rows']} (removed before split)")
    print(f"  Label conflicts     : {summary['label_conflicts_on_identical_features']}")
    print(f"  Clean rows          : {summary['clean_rows']:,}")
    print(
        f"  Target Revenue=1    : {summary['target_distribution']['purchase_1']:,} "
        f"({summary['target_distribution']['positive_rate']*100:.2f}%)"
    )
    print(f"  Columns ({len(summary['columns'])})        : {summary['columns']}")


if __name__ == "__main__":
    main()

