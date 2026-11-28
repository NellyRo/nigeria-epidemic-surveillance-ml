"""Download open Nigeria disease-surveillance data with SHA-256 verification.

Sources
-------
1. **WHO Global Health Observatory (GHO) OData API** (``https://ghoapi.azureedge.net/api/``),
   filtered to ``SpatialDim eq 'NGA'``: annual cholera, measles, meningitis and malaria
   indicators (one JSON file per indicator).
2. **Humanitarian Data Exchange (HDX), "Nigeria - Health Indicators"**
   (``https://data.humdata.org/dataset/who-data-for-nga``): WHO CSV exports for malaria
   and vaccine-preventable diseases, used to cross-check the API values.
3. **HDX, "Cholera Outbreaks in Central and West Africa" regional updates 2012-2017**
   (OCHA / regional cholera platform): **weekly** reported cholera cases for 17-18 West and
   Central African countries, including Nigeria. WHO publishes Nigeria data only as annual
   totals, so these are the weekly series the outbreak-detection models need.

Reproducibility
---------------
Every file's SHA-256 and size are recorded in ``reports/data_manifest.json`` (tracked in
Git). A normal run downloads all files and verifies each against the manifest. If an
upstream file has changed (WHO and HDX republish periodically), the script stops and
lists the changed files. ``--accept-new-version`` accepts them and rewrites the manifest.

Usage:
    python src/download_data.py                        # download + verify
    python src/download_data.py --accept-new-version   # accept upstream updates / first pin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST = REPO_ROOT / "reports" / "data_manifest.json"

GHO_API = "https://ghoapi.azureedge.net/api/"
GHO_INDICATORS = {
    "CHOLERA_0000000001": "Number of reported cases of cholera",
    "CHOLERA_0000000002": "Number of reported deaths from cholera",
    "CHOLERA_0000000003": "Cholera case fatality rate",
    "WHS3_62": "Measles - number of reported cases",
    "WHS8_110": "MCV1 immunization coverage among 1-year-olds (%)",
    "MENING_1": "Number of suspected meningitis deaths reported",
    "MENING_2": "Number of suspected meningitis cases reported",
    "MALARIA_EST_CASES": "Estimated number of malaria cases",
    "MALARIA_EST_DEATHS": "Estimated number of malaria deaths",
    "MALARIA_EST_INCIDENCE": "Estimated malaria incidence (per 1000 population at risk)",
    "MALARIA_CONF_CASES": "Number of confirmed malaria cases",
}
HDX = "https://data.humdata.org/dataset/"
HDX_WHO_NGA = {
    "hdx_who_nga_malaria.csv":
        HDX + "13d91947-4498-468f-9752-7c80fc2d9bd5/resource/adbe42d1-3de8-476b-aec3-ae41d35c796a/"
              "download/malaria_indicators_nga.csv",
    "hdx_who_nga_vaccine_preventable.csv":
        HDX + "13d91947-4498-468f-9752-7c80fc2d9bd5/resource/2347790c-50af-4870-8d9b-d727d136815c/"
              "download/vaccine_preventable_communicable_diseases_indicators_nga.csv",
}
HDX_WEEKLY_CHOLERA = {
    2012: "aca6aa56-5ecd-4926-9c03-42c3d94ee6ef/download/wca_cases2012_regcholeraplatformwca.xlsx",
    2013: "25058ffa-4b41-4d9a-b442-f7367d8d9920/download/wca_cases2013_regcholeraplatformwca.xlsx",
    2014: "6d5c8f2b-8c28-4ee9-bc1b-9a25309f87cc/download/wca_cases2014_regcholeraplatformwca.xlsx",
    2015: "fe1cbb23-fb92-4daf-8555-2862d289ae53/download/wca_cases2015_regcholeraplatformwca.xlsx",
    2016: "f963a82f-8c60-460e-9eec-98eaee813cd7/download/wca_cases2016_regcholeraplatformwca.xlsx",
    2017: "4f727349-9638-4fdd-9ce3-10d96b299c58/download/wca_cases2017_regcholeraplatformwca.xlsx",
}
HDX_WEEKLY_DATASET = "cholera-outbreaks-in-central-and-west-africa-{year}-regional-update"

log = logging.getLogger("download_data")


def sources() -> dict[str, str]:
    """Local file name -> URL for every raw input."""
    out = {f"gho_{code}_NGA.json": f"{GHO_API}{code}?$filter=SpatialDim%20eq%20%27NGA%27"
           for code in GHO_INDICATORS}
    out.update(HDX_WHO_NGA)
    for year, res in HDX_WEEKLY_CHOLERA.items():
        out[f"hdx_wca_cholera_weekly_{year}.xlsx"] = (
            f"{HDX}{HDX_WEEKLY_DATASET.format(year=year)}/resource/{res}")
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 4) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.replace(dest)
            return
        except requests.RequestException as exc:
            wait = 2 ** attempt
            log.warning("Attempt %d/%d failed for %s (%s); retrying in %ds", attempt, retries, dest.name, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed to download {url}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=RAW_DIR)
    p.add_argument("--accept-new-version", action="store_true",
                   help="accept upstream files whose SHA-256 differs from the manifest and re-pin them")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    args.out.mkdir(parents=True, exist_ok=True)
    pinned = json.loads(MANIFEST.read_text())["files"] if MANIFEST.exists() else {}
    files, changed, new = {}, [], []
    for name, url in sources().items():
        dest = args.out / name
        download(url, dest)
        digest = sha256(dest)
        files[name] = {"url": url, "sha256": digest, "bytes": dest.stat().st_size}
        if name not in pinned:
            new.append(name)
        elif pinned[name]["sha256"] != digest:
            changed.append(name)
        log.info("%-45s %8.1f KB  %s", name, dest.stat().st_size / 1024,
                 "NEW" if name in new else ("CHANGED" if name in changed else "verified"))

    if (changed or new) and not args.accept_new_version:
        log.error("SHA-256 differs from reports/data_manifest.json for %d file(s) (%s)%s. Upstream data were "
                  "updated, so results may differ from the committed reports. Re-run with --accept-new-version "
                  "to accept and re-pin.", len(changed) + len(new), ", ".join(changed + new),
                  "" if pinned else " - no manifest yet")
        return 2
    if changed or new or not MANIFEST.exists():
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps({
            "pinned_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files": files}, indent=2))
        log.info("Wrote manifest with %d files (%d new, %d changed)", len(files), len(new), len(changed))
    else:
        log.info("All %d files match the pinned SHA-256 manifest", len(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
