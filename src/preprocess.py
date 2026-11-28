"""Clean Nigeria surveillance data and engineer leakage-free time-series features.

Weekly panel (primary analysis)
-------------------------------
* Parses the six HDX regional cholera workbooks (2012-2017) into a long table of
  ``iso3, year, epi_week, cases`` for every country. The unlabelled trailing column in the
  2017 workbook is an annual *total* and is dropped (it equals the sum of weeks 1-52).
* Epidemiological weeks are dated by the Monday of the matching ISO week (2015 has 53).
* **Reporting gaps** are kept as ``NaN`` with ``reported = 0``. They are never silently
  zero-filled. Nigeria has no missing weeks in 2012-2017, but annual completeness is
  checked against WHO's annual totals (2013 is under-reported in the weekly platform; see
  ``reports/data_quality.json``).
* Features for week *t* use only data from weeks ``<= t-1`` (every series is shifted
  before it is windowed):
  - lags 1-4 and 52 of Nigeria cases;
  - rolling mean / std / max over the previous 4, 8 and 13 weeks;
  - seasonal harmonics ``sin/cos(2*pi*k*week/52.18)`` for k = 1, 2;
  - cross-border pressure: last week's cases and the previous 4-week sum in neighbouring
    Niger, Cameroon, Chad and Benin.
* Temporal split: **train = 2012-2015, test = 2016-2017**.
* **Reference outbreak weeks** (used only for evaluation, never as features) are defined
  retrospectively from training-period statistics only. A week is a surge week if its
  cases are >= max(30, 3 x the median weekly count of 2012-2015) and it belongs to a run
  of >= 2 such weeks (gaps of a single week are bridged). Each run is an outbreak event.

Annual panel (secondary)
------------------------
WHO GHO indicators for Nigeria (cholera cases/deaths/CFR, measles cases and MCV1
coverage, meningitis cases/deaths, malaria estimates), one row per year, with
recomputed case-fatality rates. The HDX WHO CSV exports are cross-checked against the
GHO API values.

Outputs:
    data/processed/nigeria_surveillance_panel.parquet   weekly Nigeria panel + features
    data/processed/regional_cholera_weekly.parquet      weekly long table, all countries
    data/processed/nigeria_annual_indicators.parquet    annual WHO indicators
    reports/data_quality.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"

COUNTRY = "NGA"
NEIGHBOURS = ["NER", "CMR", "TCD", "BEN"]
TRAIN_YEARS = (2012, 2015)
TEST_YEARS = (2016, 2017)
LAGS = (1, 2, 3, 4, 52)
WINDOWS = (4, 8, 13)
SURGE_MULTIPLIER = 3.0
SURGE_MIN_CASES = 30
WEEKS_PER_YEAR = 52.18

log = logging.getLogger("preprocess")


# --------------------------------------------------------------------------- #
# Weekly regional cholera
# --------------------------------------------------------------------------- #
def parse_weekly_workbook(path: Path, year: int) -> pd.DataFrame:
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    week_cols = {}
    for j, h in enumerate(header):
        m = re.fullmatch(r"(?:W|Week)\s*(\d{1,2})", str(h).strip()) if h is not None else None
        if m:
            week_cols[j] = int(m.group(1))
    out = []
    for r in rows[1:]:
        iso3 = r[0]
        if not isinstance(iso3, str) or not re.fullmatch(r"[A-Z]{3}", iso3):
            continue  # skips the HXL hashtag row
        for j, wk in week_cols.items():
            v = r[j] if j < len(r) else None
            out.append({"iso3": iso3, "country": r[1], "year": year, "epi_week": wk,
                        "cases": float(v) if isinstance(v, (int, float)) else np.nan})
    return pd.DataFrame(out)


def load_weekly(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob("hdx_wca_cholera_weekly_*.xlsx")):
        year = int(re.search(r"(\d{4})", path.stem).group(1))
        frames.append(parse_weekly_workbook(path, year))
    if not frames:
        raise FileNotFoundError("No weekly cholera workbooks; run src/download_data.py first")
    df = pd.concat(frames, ignore_index=True)
    df["iso3"] = df["iso3"].replace({"SIL": "SLE"})  # Sierra Leone is coded SIL in the source
    df["date"] = [pd.Timestamp(date.fromisocalendar(y, w, 1)) for y, w in zip(df.year, df.epi_week)]
    df["reported"] = df["cases"].notna().astype(int)
    return df.sort_values(["iso3", "date"]).reset_index(drop=True)


def past_only(s: pd.Series) -> pd.Series:
    """Values strictly before t (shift by one week) - the basis of every feature."""
    return s.shift(1)


def build_features(series: pd.DataFrame, neighbours: pd.DataFrame | None = None) -> pd.DataFrame:
    """series: columns date, cases (one row per week, sorted). Returns feature frame aligned to date."""
    df = series.sort_values("date").reset_index(drop=True).copy()
    y = df["cases"]
    for k in LAGS:
        df[f"lag_{k}"] = y.shift(k)
    prev = past_only(y)
    for w in WINDOWS:
        df[f"roll_mean_{w}"] = prev.rolling(w, min_periods=w).mean()
        df[f"roll_std_{w}"] = prev.rolling(w, min_periods=w).std()
        df[f"roll_max_{w}"] = prev.rolling(w, min_periods=w).max()
    woy = df["date"].dt.isocalendar().week.astype(float)
    for k in (1, 2):
        df[f"sin_{k}"] = np.sin(2 * np.pi * k * woy / WEEKS_PER_YEAR)
        df[f"cos_{k}"] = np.cos(2 * np.pi * k * woy / WEEKS_PER_YEAR)
    if neighbours is not None and len(neighbours):
        nb = (neighbours.groupby("date")["cases"].sum(min_count=1)
              .reindex(df["date"]).reset_index(drop=True))
        df["neighbour_lag_1"] = nb.shift(1).to_numpy()
        df["neighbour_sum_4"] = nb.shift(1).rolling(4, min_periods=4).sum().to_numpy()
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    pat = re.compile(r"^(lag_|roll_|sin_|cos_|neighbour_)")
    return [c for c in df.columns if pat.match(c)]


def label_surges(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Reference outbreak weeks: runs (>= 2 weeks, single-week gaps bridged) with cases >= threshold."""
    df = df.copy()
    above = (df["cases"] >= threshold).to_numpy()
    bridged = above.copy()
    for i in range(1, len(above) - 1):
        if not above[i] and above[i - 1] and above[i + 1]:
            bridged[i] = True
    event = np.zeros(len(df), dtype=int)
    eid, i = 0, 0
    while i < len(bridged):
        if bridged[i]:
            j = i
            while j + 1 < len(bridged) and bridged[j + 1]:
                j += 1
            if j - i + 1 >= 2:
                eid += 1
                event[i:j + 1] = eid
            i = j + 1
        else:
            i += 1
    df["reference_surge"] = (event > 0).astype(int)
    df["event_id"] = event
    return df


def split_label(year: int) -> str:
    if TRAIN_YEARS[0] <= year <= TRAIN_YEARS[1]:
        return "train"
    if TEST_YEARS[0] <= year <= TEST_YEARS[1]:
        return "test"
    return "other"


def build_nigeria_panel(weekly: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    nga = weekly[weekly.iso3 == COUNTRY][["date", "year", "epi_week", "cases", "reported"]]
    nb = weekly[weekly.iso3.isin(NEIGHBOURS)][["date", "iso3", "cases"]]
    panel = build_features(nga, nb)
    panel["split"] = panel["year"].map(split_label)
    train_cases = panel.loc[panel.split == "train", "cases"]
    threshold = max(SURGE_MIN_CASES, SURGE_MULTIPLIER * float(train_cases.median()))
    panel = label_surges(panel, threshold)
    info = {"surge_threshold_cases": threshold, "train_median_weekly_cases": float(train_cases.median())}
    return panel, info


# --------------------------------------------------------------------------- #
# Annual WHO indicators
# --------------------------------------------------------------------------- #
def load_gho(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(raw_dir.glob("gho_*_NGA.json")):
        code = path.stem[len("gho_"):-len("_NGA")]
        for v in json.loads(path.read_text())["value"]:
            if v.get("NumericValue") is None or v.get("Dim1") not in (None, "BTSX", "SEX_BTSX"):
                continue
            rows.append({"indicator": code, "year": int(v["TimeDim"]), "value": float(v["NumericValue"])})
    return pd.DataFrame(rows).drop_duplicates(["indicator", "year"])


def build_annual(gho: pd.DataFrame) -> pd.DataFrame:
    wide = gho.pivot(index="year", columns="indicator", values="value").sort_index()
    names = {"CHOLERA_0000000001": "cholera_cases", "CHOLERA_0000000002": "cholera_deaths",
             "CHOLERA_0000000003": "cholera_cfr_reported", "WHS3_62": "measles_cases",
             "WHS8_110": "mcv1_coverage", "MENING_1": "meningitis_deaths", "MENING_2": "meningitis_cases",
             "MALARIA_EST_CASES": "malaria_est_cases", "MALARIA_EST_DEATHS": "malaria_est_deaths",
             "MALARIA_EST_INCIDENCE": "malaria_est_incidence_per_1000", "MALARIA_CONF_CASES": "malaria_conf_cases"}
    wide = wide.rename(columns=names)
    wide["cholera_cfr_pct"] = 100 * wide["cholera_deaths"] / wide["cholera_cases"]
    if {"meningitis_deaths", "meningitis_cases"} <= set(wide.columns):
        wide["meningitis_cfr_pct"] = 100 * wide["meningitis_deaths"] / wide["meningitis_cases"]
    wide["malaria_est_cfr_pct"] = 100 * wide["malaria_est_deaths"] / wide["malaria_est_cases"]
    return wide.reset_index()


def hdx_crosscheck(gho: pd.DataFrame, raw_dir: Path = RAW_DIR) -> dict:
    """Agreement between HDX WHO CSV exports and the GHO API for shared indicator-years."""
    frames = []
    for path in sorted(raw_dir.glob("hdx_who_nga_*.csv")):
        d = pd.read_csv(path)
        d = d[d["COUNTRY (CODE)"] == COUNTRY]
        if "DIMENSION (CODE)" in d.columns:
            d = d[d["DIMENSION (CODE)"].isna() | d["DIMENSION (CODE)"].isin(["BTSX", "SEX_BTSX"])]
        frames.append(d.rename(columns={"GHO (CODE)": "indicator", "YEAR (DISPLAY)": "year", "Numeric": "hdx"})
                      [["indicator", "year", "hdx"]])
    hdx = pd.concat(frames).dropna().drop_duplicates(["indicator", "year"])
    hdx["year"] = hdx["year"].astype(int)
    m = gho.merge(hdx, on=["indicator", "year"], how="inner")
    rel = (m["value"] - m["hdx"]).abs() / m["value"].abs().clip(lower=1e-9)
    per = {k: {"pairs": int(len(g)), "agree_within_0.5pct": float((rel[g.index] <= 0.005).mean())}
           for k, g in m.groupby("indicator")}
    return {"indicator_year_pairs": int(len(m)), "agree_within_0.5pct": float((rel <= 0.005).mean()),
            "per_indicator": per}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Preprocess Nigeria surveillance data")
    p.add_argument("--raw", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    weekly = load_weekly(args.raw)
    panel, surge_info = build_nigeria_panel(weekly)
    gho = load_gho(args.raw)
    annual = build_annual(gho)

    args.out.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.out / "nigeria_surveillance_panel.parquet", index=False)
    weekly.to_parquet(args.out / "regional_cholera_weekly.parquet", index=False)
    annual.to_parquet(args.out / "nigeria_annual_indicators.parquet", index=False)

    nga = weekly[weekly.iso3 == COUNTRY]
    weekly_totals = nga.groupby("year")["cases"].sum()
    who_totals = annual.set_index("year")["cholera_cases"].dropna()
    completeness = {int(y): {"weekly_platform_sum": float(weekly_totals[y]),
                             "who_gho_annual": float(who_totals[y]) if y in who_totals.index else None,
                             "ratio": round(float(weekly_totals[y] / who_totals[y]), 3) if y in who_totals.index else None}
                    for y in weekly_totals.index}
    events = (panel[panel.event_id > 0].groupby("event_id")
              .agg(start=("date", "min"), end=("date", "max"), weeks=("date", "size"),
                   cases=("cases", "sum"), peak=("cases", "max"), split=("split", "first")))
    quality = {
        "weekly": {
            "countries": sorted(weekly.iso3.unique().tolist()),
            "weeks_nigeria": int(len(nga)), "missing_weeks_nigeria": int(nga.cases.isna().sum()),
            "missing_week_share_by_country": weekly.groupby("iso3")["cases"].apply(lambda s: round(float(s.isna().mean()), 3)).to_dict(),
            "nigeria_annual_completeness_vs_who": completeness,
            "train_weeks": int((panel.split == "train").sum()), "test_weeks": int((panel.split == "test").sum()),
            **surge_info,
            "reference_events": [{"event_id": int(i), "start": str(r.start.date()), "end": str(r.end.date()),
                                  "weeks": int(r.weeks), "cases": float(r.cases), "peak_weekly": float(r.peak),
                                  "split": r.split} for i, r in events.iterrows()],
        },
        "annual": {
            "indicators": sorted(gho.indicator.unique().tolist()),
            "year_range_by_indicator": {k: [int(g.year.min()), int(g.year.max()), int(len(g))]
                                        for k, g in gho.groupby("indicator")},
            "hdx_vs_gho_crosscheck": hdx_crosscheck(gho, args.raw),
        },
    }
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "data_quality.json").write_text(json.dumps(quality, indent=2, default=str))
    log.info("Weekly panel: %d weeks (%d train / %d test); %d reference events; threshold %.0f cases/week",
             len(panel), quality["weekly"]["train_weeks"], quality["weekly"]["test_weeks"],
             len(events), surge_info["surge_threshold_cases"])
    log.info("Annual panel: %d years x %d indicators", len(annual), len(gho.indicator.unique()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
