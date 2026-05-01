from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd 


# -----------------------------------------------------------------------------
# ANRAM constants reproduced from Austroads AP-R451-14 Appendix C and Table 4.2
# -----------------------------------------------------------------------------

CRASH_TYPES = ["Run-off-road", "Head-on", "Intersection", "Pedestrian", "Other"]
ROAD_STEREOTYPES = [
    "Rural undivided",
    "Rural divided/freeway",
    "Urban freeway",
    "Urban divided",
    "Urban undivided",
    "Urban local",
]
# SPF: safety performance function parameters A and B by crash type and road stereotype. 
# These are the core of the ANRAM model and are reproduced here as constants for transparency 
# and ease of use. They are derived from the calibration dataset and represent the baseline risk 
# profiles for each crash type and road stereotype combination.
SPF_A: Dict[str, Dict[str, float]] = {
    "Run-off-road": {
        "Rural undivided": 6.5e-03,
        "Rural divided/freeway": 2.30e-05,
        "Urban freeway": 1.26e-05,
        "Urban divided": 3.07e-05,
        "Urban undivided": 7.96e-04,
        "Urban local": 7.58e-03,
    },
    "Head-on": {
        "Rural undivided": 4.68e-05,
        "Rural divided/freeway": 1.31e-08,
        "Urban freeway": 2.95e-07,
        "Urban divided": 1.66e-06,
        "Urban undivided": 1.45e-05,
        "Urban local": 1.08e-03,
    },
    "Intersection": {
        "Rural undivided": 4.95e-06,
        "Rural divided/freeway": 7.7e-07,
        "Urban freeway": 1.80e-07,
        "Urban divided": 3.43e-01,
        "Urban undivided": 1.59e-04,
        "Urban local": 4.86e-04,
    },
    "Pedestrian": {
        "Rural undivided": 1.62e-06,
        "Rural divided/freeway": 1.50e-06,
        "Urban freeway": 1.06e-06,
        "Urban divided": 1.37e-05,
        "Urban undivided": 4.60e-05,
        "Urban local": 2.42e-07,
    },
    "Other": {
        "Rural undivided": 1.99e-05,
        "Rural divided/freeway": 1.04e-05,
        "Urban freeway": 2.25e-05,
        "Urban divided": 5.69e-05,
        "Urban undivided": 1.83e-05,
        "Urban local": 3.91e-04,
    },
}

SPF_B: Dict[str, Dict[str, float]] = {
    "Run-off-road": {
        "Rural undivided": 0.427,
        "Rural divided/freeway": 1.000,
        "Urban freeway": 1.000,
        "Urban divided": 1.000,
        "Urban undivided": 0.712,
        "Urban local": 0.522,
    },
    "Head-on": {
        "Rural undivided": 0.847,
        "Rural divided/freeway": 1.480,
        "Urban freeway": 1.000,
        "Urban divided": 1.000,
        "Urban undivided": 1.000,
        "Urban local": 0.576,
    },
    "Intersection": {
        "Rural undivided": 1.126,
        "Rural divided/freeway": 1.000,
        "Urban freeway": 1.000,
        "Urban divided": 0.106,
        "Urban undivided": 0.943,
        "Urban local": 0.885,
    },
    "Pedestrian": {
        "Rural undivided": 1.000,
        "Rural divided/freeway": 1.000,
        "Urban freeway": 1.000,
        "Urban divided": 1.000,
        "Urban undivided": 1.000,
        "Urban local": 1.628,
    },
    "Other": {
        "Rural undivided": 1.000,
        "Rural divided/freeway": 1.000,
        "Urban freeway": 1.000,
        "Urban divided": 1.000,
        "Urban undivided": 1.144,
        "Urban local": 0.858,
    },
}

CALIBRATION_FACTORS: Dict[str, Dict[str, float]] = {
    "Run-off-road": {
        "Rural undivided": 0.72,
        "Rural divided/freeway": 1.20,
        "Urban freeway": 1.61,
        "Urban divided": 0.90,
        "Urban undivided": 1.02,
        "Urban local": 1.40,
    },
    "Head-on": {
        "Rural undivided": 0.53,
        "Rural divided/freeway": 1.38,
        "Urban freeway": 5.29,
        "Urban divided": 2.15,
        "Urban undivided": 0.64,
        "Urban local": 0.40,
    },
    "Intersection": {
        "Rural undivided": 0.57,
        "Rural divided/freeway": 12.69,
        "Urban freeway": 0.84,
        "Urban divided": 0.96,
        "Urban undivided": 0.90,
        "Urban local": 0.56,
    },
    "Pedestrian": {
        "Rural undivided": 1.00,
        "Rural divided/freeway": 1.00,
        "Urban freeway": 1.00,
        "Urban divided": 1.00,
        "Urban undivided": 1.00,
        "Urban local": 1.00,
    },
    "Other": {
        "Rural undivided": 0.61,
        "Rural divided/freeway": 1.62,
        "Urban freeway": 1.06,
        "Urban divided": 1.01,
        "Urban undivided": 0.91,
        "Urban local": 1.23,
    },
}

EB_OVERDISPERSION_K = 0.45


# -----------------------------------------------------------------------------
# Configuration helpers
# -----------------------------------------------------------------------------


DEFAULT_COLUMNS = {
    "section_id": "Smoothed Section ID",
    "road_name": "Road name",
    "section": "Section",
    "distance": "Distance",
    "length": "Length",
    "aadt": "Vehicle flow (AADT)",
    "area_type": "Area type",
    "carriageway": "Carriageway",
    "srs_runoff_driver": "Vehicle SRS Run-Off LOC Driver-Side",
    "srs_runoff_passenger": "Vehicle SRS Run-Off LOC Passenger-Side",
    "srs_headon_loc": "Vehicle SRS Head-On LOC",
    "srs_headon_overtaking": "Vehicle SRS Head-On Overtaking",
    "srs_intersection": "Vehicle SRS Intersection",
    "srs_property_access": "Vehicle SRS Property Access",
    "srs_total_smoothed": "Vehicle SRS Total Smoothed",
    "star_rating_smoothed": "Vehicle Star Rating Smoothed",
    "obs_headon": "Head-on",
    "obs_intersection": "Intersection",
    "obs_other": "Other",
    "obs_pedestrian": "Pedestrian",
    "obs_runoff": "Run-off-road",
}


@dataclass
class ANRAMConfig:
    section_id_col: str = DEFAULT_COLUMNS["section_id"]
    road_name_col: str = DEFAULT_COLUMNS["road_name"]
    section_col: str = DEFAULT_COLUMNS["section"]
    distance_col: str = DEFAULT_COLUMNS["distance"]
    length_col: str = DEFAULT_COLUMNS["length"]
    aadt_col: str = DEFAULT_COLUMNS["aadt"]
    area_type_col: str = DEFAULT_COLUMNS["area_type"]
    carriageway_col: str = DEFAULT_COLUMNS["carriageway"]
    srs_runoff_driver_col: str = DEFAULT_COLUMNS["srs_runoff_driver"]
    srs_runoff_passenger_col: str = DEFAULT_COLUMNS["srs_runoff_passenger"]
    srs_headon_loc_col: str = DEFAULT_COLUMNS["srs_headon_loc"]
    srs_headon_overtaking_col: str = DEFAULT_COLUMNS["srs_headon_overtaking"]
    srs_intersection_col: str = DEFAULT_COLUMNS["srs_intersection"]
    srs_property_access_col: str = DEFAULT_COLUMNS["srs_property_access"]
    srs_total_smoothed_col: str = DEFAULT_COLUMNS["srs_total_smoothed"]
    star_rating_smoothed_col: str = DEFAULT_COLUMNS["star_rating_smoothed"]
    obs_headon_col: str = DEFAULT_COLUMNS["obs_headon"]
    obs_intersection_col: str = DEFAULT_COLUMNS["obs_intersection"]
    obs_other_col: str = DEFAULT_COLUMNS["obs_other"]
    obs_pedestrian_col: str = DEFAULT_COLUMNS["obs_pedestrian"]
    obs_runoff_col: str = DEFAULT_COLUMNS["obs_runoff"]
    road_stereotype_col: Optional[str] = None
    jurisdiction_code: int = 3  # Queensland
    eb_overdispersion_k: float = EB_OVERDISPERSION_K


# -----------------------------------------------------------------------------
# I/O helpers
# -----------------------------------------------------------------------------


def load_tabular_file(path: str | Path, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """
    Load a tabular file (Excel, CSV, TSV) into a DataFrame based on file extension. This utility 
    abstracts away the file format details and allows users to provide data in their preferred format 
    without needing to change the code.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv" or suffix == ".txt":
        return pd.read_csv(path, sep="\t")
    raise ValueError(f"Unsupported file format: {path.suffix}")


# -----------------------------------------------------------------------------
# Core ANRAM logic
# -----------------------------------------------------------------------------


def coerce_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """
    Coerce specified columns to numeric, setting non-convertible values to NaN
    """
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df



def infer_road_stereotype(area_type: float | int | str, carriageway: float | int | str, aadt: float) -> str:
    """Infer the six ANRAM road stereotypes using the report's indicative rules.

    Notes:
    - Area type 1 is treated as rural/open, 2 as urban. If strings are supplied, matching is attempted.
    - Carriageway 1/2 are treated as divided carriageways, 3 as undivided.
    - Urban freeway vs urban divided is distinguished by AADT threshold from the report's Table 5.3.


    """
    area_str = str(area_type).strip().lower()
    # carriageway may be numeric or string. If string, attempt to coerce to numeric and fall back to string 
    # matching if that fails.
    carr = pd.to_numeric(pd.Series([carriageway]), errors="coerce").iloc[0]
    # If AADT is not numeric, attempt to coerce to numeric and fall back to NaN if that fails.
    aadt = float(aadt) if pd.notna(aadt) else np.nan

    if area_str in {"1", "rural", "rural / open area", "open", "open area"}:
        is_rural = True
    elif area_str in {"2", "urban", "urban / rural town or village", "town", "village"}:
        is_rural = False
    else:
        is_rural = bool(pd.isna(carr) or area_str.startswith("1"))

    is_divided = carr in {1, 2}

    if is_rural:
        return "Rural divided/freeway" if is_divided else "Rural undivided"

    if is_divided:
        if pd.notna(aadt) and aadt >= 24000:
            return "Urban freeway"
        return "Urban divided"

    # inferring aadt as this is a trial dataset
    # typically aadt is a crucial step in data prep, along with star rating.
    if pd.notna(aadt) and 100 <= aadt < 10000:
        return "Urban local"
    return "Urban undivided"



def prepare_segment_level_fields(df: pd.DataFrame, config: ANRAMConfig) -> pd.DataFrame:
    df = df.copy()

    numeric_cols = [
        config.length_col,
        config.aadt_col,
        config.distance_col,
        config.carriageway_col,
        config.area_type_col,
        config.srs_runoff_driver_col,
        config.srs_runoff_passenger_col,
        config.srs_headon_loc_col,
        config.srs_headon_overtaking_col,
        config.srs_intersection_col,
        config.srs_property_access_col,
        config.srs_total_smoothed_col,
        config.star_rating_smoothed_col,
        config.obs_headon_col,
        config.obs_intersection_col,
        config.obs_other_col,
        config.obs_pedestrian_col,
        config.obs_runoff_col,
    ]
    df = coerce_numeric(df, numeric_cols)

    # Crash-type SRS proxies aligned to the report structure.
    df["srs_runoff"] = df[config.srs_runoff_driver_col].fillna(0) + df[config.srs_runoff_passenger_col].fillna(0)
    df["srs_headon"] = df[config.srs_headon_loc_col].fillna(0) + df[config.srs_headon_overtaking_col].fillna(0)
    df["srs_intersection"] = df[config.srs_intersection_col].fillna(0)
    # ANRAM defines Other SRS as the average of Head-on SRS and Intersection SRS.
    df["srs_other"] = (df["srs_headon"] + df["srs_intersection"]) / 2.0
    # Pedestrian was not calibrated in ANRAM v1.0. We still carry observed pedestrian counts and
    # use a neutral SRS of 1 when no explicit pedestrian vehicle SRS exists.
    df["srs_pedestrian"] = 1.0

    df["observed_runoff"] = df[config.obs_runoff_col].fillna(0)
    df["observed_headon"] = df[config.obs_headon_col].fillna(0)
    df["observed_intersection"] = df[config.obs_intersection_col].fillna(0)
    df["observed_pedestrian"] = df[config.obs_pedestrian_col].fillna(0)
    df["observed_other"] = df[config.obs_other_col].fillna(0)

    if config.road_stereotype_col and config.road_stereotype_col in df.columns:
        df["road_stereotype"] = df[config.road_stereotype_col].astype(str)
    else:
        df["road_stereotype"] = df.apply(
            lambda row: infer_road_stereotype(
                row[config.area_type_col],
                row[config.carriageway_col],
                row[config.aadt_col],
            ),
            axis=1,
        )

    return df



def aggregate_to_sections(df: pd.DataFrame, config: ANRAMConfig) -> pd.DataFrame:
    grouped = df.groupby(config.section_id_col, dropna=False)

    section_df = grouped.agg(
        road_name=(config.road_name_col, lambda s: s.dropna().astype(str).iloc[0] if not s.dropna().empty else ""),
        section=(config.section_col, lambda s: s.dropna().astype(str).iloc[0] if not s.dropna().empty else ""),
        road_stereotype=("road_stereotype", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
        segment_count=(config.length_col, "size"),
        length_km=(config.length_col, "sum"),
        mean_aadt=(config.aadt_col, "mean"),
        srs_runoff=("srs_runoff", "mean"),
        srs_headon=("srs_headon", "mean"),
        srs_intersection=("srs_intersection", "mean"),
        srs_pedestrian=("srs_pedestrian", "mean"),
        srs_other=("srs_other", "mean"),
        srs_total_smoothed=(config.srs_total_smoothed_col, "mean"),
        star_rating_smoothed=(config.star_rating_smoothed_col, "mean"),
        property_access_srs=(config.srs_property_access_col, "mean"),
        observed_runoff=("observed_runoff", "sum"),
        observed_headon=("observed_headon", "sum"),
        observed_intersection=("observed_intersection", "sum"),
        observed_pedestrian=("observed_pedestrian", "sum"),
        observed_other=("observed_other", "sum"),
    ).reset_index().rename(columns={config.section_id_col: "section_id"})

    section_df["observed_total"] = section_df[
        [
            "observed_runoff",
            "observed_headon",
            "observed_intersection",
            "observed_pedestrian",
            "observed_other",
        ]
    ].sum(axis=1)
    return section_df



def compute_weighting_factors(section_df: pd.DataFrame) -> pd.DataFrame:
    section_df = section_df.copy()
    for crash_type, srs_col in [
        ("Run-off-road", "srs_runoff"),
        ("Head-on", "srs_headon"),
        ("Intersection", "srs_intersection"),
        ("Pedestrian", "srs_pedestrian"),
        ("Other", "srs_other"),
    ]:
        avg_col = f"avg_{srs_col}_stereotype"
        wf_col = f"wf_{crash_type.lower().replace('-', '_').replace(' ', '_')}"
        section_df[avg_col] = section_df.groupby("road_stereotype")[srs_col].transform("mean")
        denom = section_df[avg_col].replace(0, np.nan)
        section_df[wf_col] = section_df[srs_col] / denom
        section_df[wf_col] = section_df[wf_col].fillna(1.0)
    return section_df



def mean_fsi(crash_type: str, road_stereotype: str, length_km: float, aadt: float) -> float:
    """
    Compute mean FSI for a given crash type and road stereotype using the SPF parameters. 
    This function encapsulates the core mathematical relationship of the ANRAM model, where 
    the expected crash frequency (FSI) is a function of road length, traffic volume (AADT), 
    and the specific risk profile defined by the SPF parameters A and B for each crash type 
    and road stereotype combination. The AADT is capped at 0 to avoid negative values, which 
    would not make sense in this context. The resulting mean FSI represents the baseline risk 
    for that segment before applying calibration factors and empirical Bayes weighting.
    """
    aadt = max(float(aadt), 0.0)
    return float(length_km) * SPF_A[crash_type][road_stereotype] * (aadt ** SPF_B[crash_type][road_stereotype])



def compute_predictions(section_df: pd.DataFrame, k_overdispersion: float) -> pd.DataFrame:
    """Compute predicted FSI and ANRAM FSI for each crash type and overall totals.
    This is the core of the ANRAM v2 model, applying the SPF, calibration factors, 
    and empirical Bayes weighting to produce the final risk estimates. The function 
    is structured with intermediate steps for mean FSI, predicted FSI, 
    EB weighting, and final ANRAM FSI. 
    """

    section_df = section_df.copy()
    # obs_cols: mapping of crash type to observed count column in section_df
    # wf_cols: mapping of crash type to weighting factor column in section_df
    obs_cols = {
        "Run-off-road": "observed_runoff",
        "Head-on": "observed_headon",
        "Intersection": "observed_intersection",
        "Pedestrian": "observed_pedestrian",
        "Other": "observed_other",
    }
    wf_cols = {
        "Run-off-road": "wf_run_off_road",
        "Head-on": "wf_head_on",
        "Intersection": "wf_intersection",
        "Pedestrian": "wf_pedestrian",
        "Other": "wf_other",
    }
    # For each crash type, compute mean FSI from SPF, apply calibration factor and weighting 
    # factor to get predicted FSI, then compute Empirical Bayes weighting and final ANRAM FSI.
    for crash_type in CRASH_TYPES:
        safe_name = crash_type.lower().replace("-", "").replace(" ", "_")
        section_df[f"mean_fsi_{safe_name}"] = section_df.apply(
            lambda row: mean_fsi(crash_type, row["road_stereotype"], row["length_km"], row["mean_aadt"]),
            axis=1,
        )
        section_df[f"predicted_fsi_{safe_name}"] = section_df.apply(
            lambda row: CALIBRATION_FACTORS[crash_type][row["road_stereotype"]]
            * row[wf_cols[crash_type]]
            * row[f"mean_fsi_{safe_name}"],
            axis=1,
        )

        # Empirical Bayes weighting from Equation 5
        section_df[f"eb_weight_{safe_name}"] = 1.0 / (
            1.0 + k_overdispersion * (section_df[f"predicted_fsi_{safe_name}"] / section_df["length_km"].replace(0, np.nan))
        )
        section_df[f"eb_weight_{safe_name}"] = section_df[f"eb_weight_{safe_name}"].replace([np.inf, -np.inf], np.nan).fillna(1.0)

        section_df[f"anram_fsi_{safe_name}"] = (
            section_df[f"eb_weight_{safe_name}"] * section_df[f"predicted_fsi_{safe_name}"]
            + (1.0 - section_df[f"eb_weight_{safe_name}"]) * section_df[obs_cols[crash_type]]
        )

    pred_cols = [f"predicted_fsi_{ct.lower().replace('-', '').replace(' ', '_')}" for ct in CRASH_TYPES]
    anram_cols = [f"anram_fsi_{ct.lower().replace('-', '').replace(' ', '_')}" for ct in CRASH_TYPES]

    section_df["predicted_fsi_total"] = section_df[pred_cols].sum(axis=1)
    section_df["anram_fsi_total"] = section_df[anram_cols].sum(axis=1)
    section_df["predicted_fsi_per_km"] = section_df["predicted_fsi_total"] / section_df["length_km"].replace(0, np.nan)
    section_df["anram_fsi_per_km"] = section_df["anram_fsi_total"] / section_df["length_km"].replace(0, np.nan)

    return section_df



def add_risk_bands(section_df: pd.DataFrame) -> pd.DataFrame:
    section_df = section_df.copy()
    # Based on indicative Table 5.1 total ANRAM SRS categories.
    bins = [-np.inf, 10.7, 19.0, 29.3, 46.2, np.inf]
    labels = ["Very low", "Low", "Intermediate", "High", "Very high"]
    section_df["srs_total_band"] = pd.cut(section_df["srs_total_smoothed"], bins=bins, labels=labels)

    # Simple ranking band for ANRAM FSI per km using quintiles within the analysed dataset.
    try:
        section_df["anram_fsi_band"] = pd.qcut(
            section_df["anram_fsi_per_km"].rank(method="first"),
            q=5,
            labels=["Very low", "Low", "Intermediate", "High", "Very high"],
        )
    except ValueError:
        section_df["anram_fsi_band"] = "Intermediate"
    return section_df



def build_anram_v2(df: pd.DataFrame, config: Optional[ANRAMConfig] = None) -> Dict[str, pd.DataFrame]:
    config = config or ANRAMConfig()
    seg_df = prepare_segment_level_fields(df, config)
    section_df = aggregate_to_sections(seg_df, config)
    section_df = compute_weighting_factors(section_df)
    section_df = compute_predictions(section_df, config.eb_overdispersion_k)
    section_df = add_risk_bands(section_df)

    priority_df = section_df.sort_values(["anram_fsi_total", "anram_fsi_per_km"], ascending=False).reset_index(drop=True)

    stereotype_summary = (
        section_df.groupby("road_stereotype")
        .agg(
            sections=("section_id", "nunique"),
            total_length_km=("length_km", "sum"),
            total_observed_fsi=("observed_total", "sum"),
            total_predicted_fsi=("predicted_fsi_total", "sum"),
            total_anram_fsi=("anram_fsi_total", "sum"),
            avg_srs_total=("srs_total_smoothed", "mean"),
        )
        .reset_index()
    )

    return {
        "segments_enriched": seg_df,
        "sections": section_df,
        "priority_ranking": priority_df,
        "stereotype_summary": stereotype_summary,
    }


# -----------------------------------------------------------------------------
# Reporting helpers
# -----------------------------------------------------------------------------


def write_outputs(outputs: Dict[str, pd.DataFrame], output_path: str | Path) -> None:
    output_path = Path(output_path)
    if output_path.suffix.lower() in {".xlsx", ".xlsm"}:
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            for sheet_name, df in outputs.items():
                df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
        return

    if output_path.suffix.lower() == ".csv":
        outputs["sections"].to_csv(output_path, index=False)
        return

    raise ValueError("Output path must be .xlsx/.xlsm or .csv")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ANRAM v2 Python reconstruction for iRAP-coded datasets.")
    parser.add_argument("input_path", help="Input Excel/CSV/TSV file containing segment-level iRAP data.")
    parser.add_argument("output_path", help="Output .xlsx or .csv file.")
    parser.add_argument("--sheet-name", default=None, help="Sheet name to read from Excel inputs.")
    parser.add_argument(
        "--config-json",
        default=None,
        help=(
            "Optional JSON file containing ANRAMConfig field overrides, for example a custom road_stereotype_col."
        ),
    )
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    config = ANRAMConfig()
    if args.config_json:
        overrides = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
        config = ANRAMConfig(**{**config.__dict__, **overrides})

    df = load_tabular_file(args.input_path, sheet_name=args.sheet_name)
    outputs = build_anram_v2(df, config)
    write_outputs(outputs, args.output_path)

    top = outputs["priority_ranking"].head(10)[
        [
            "section_id",
            "road_name",
            "section",
            "road_stereotype",
            "length_km",
            "observed_total",
            "predicted_fsi_total",
            "anram_fsi_total",
            "anram_fsi_per_km",
            "srs_total_smoothed",
            "srs_total_band",
        ]
    ]
    print("ANRAM v2 run complete. Top ranked sections:")
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
