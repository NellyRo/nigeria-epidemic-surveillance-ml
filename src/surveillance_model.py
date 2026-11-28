"""Outbreak detection and incidence forecasting for weekly cholera in Nigeria.

Detectors
---------
1. **Farrington-flexible baseline** (Farrington et al. 1996, Noufaily et al. 2013), refitted
   prospectively for every week *t* using only data observed before *t*:
   * baseline = all weeks up to *t-27* (the latest 26 weeks are excluded so an ongoing
     outbreak cannot inflate its own baseline);
   * quasi-Poisson GLM ``log mu = a + b*time + seasonal period``, where the 10-level
     period factor is a 7-week window centred on the current calendar week plus nine
     5-week blocks covering the rest of the year;
   * the trend is kept only if significant (p < 0.05, dispersion-adjusted) and if it does
     not extrapolate above the largest baseline count;
   * past outbreaks are down-weighted (Anscombe residual > 2.58 -> weight ~ s^-2) and the
     model is refitted;
   * threshold = upper (1 - alpha) quantile of a negative binomial with mean mu_t and
     dispersion phi; alert if y_t > threshold and the last 4 weeks total > 5 cases.
2. **Ridge regression** on log1p(cases) and 3. **gradient boosting**
   (``HistGradientBoostingRegressor``, Poisson loss): one-week-ahead forecasts from lagged,
   rolling, seasonal and cross-border features (all computed from weeks <= t-1; count
   features enter on the log1p scale). Prediction intervals use an NB2 distribution
   (variance mu + mu^2/theta) with theta estimated by the method of moments from
   expanding-window out-of-fold forecasts within the training period. Alerts use the same
   rule as above.
4. **Seasonal naive** (same week last year) as a forecasting reference.

Validation
----------
* Train on 2012-2015, test on 2016-2017. Never shuffled; the ML models are fitted once
  on training weeks and forecast test weeks from observed lags.
* **Threshold calibration:** for each detector, alpha in {0.10, 0.05, 0.01, 0.001} is chosen
  by week-level F1 on training-period alerts (Farrington: prospective run over 2014-2015;
  ML: out-of-fold forecasts). Test data are never used to tune alpha.
* **Forecast metrics:** MAE, RMSE and MAPE (MAPE over weeks with >= 1 case).
* **Alert metrics:** week-level precision / recall / F1 against reference surge weeks
  (defined in ``preprocess.py``); event-level detection, delay to first alert, false-alarm weeks.
* **Simulation study:** synthetic outbreaks (size ~ Poisson(k x sd of baseline weekly
  counts), timing ~ lognormal) injected into the real 2016 series; probability of
  detection for k = 0.5, 1, 2, 4, 8.
* **Annual check:** a prospective quasi-Poisson threshold (previous 10 years, log-linear
  trend) flags epidemic years in WHO's annual measles (1974-2025) and cholera-death
  (1970-2016) series.

Outputs: reports/surveillance_metrics.json, reports/outbreak_detection_trends.png,
reports/forecast_residuals.png
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import PROCESSED_DIR, REPO_ROOT, build_features, feature_columns  # noqa: E402

REPORTS_DIR = REPO_ROOT / "reports"
SEED = 42
ALPHAS = (0.10, 0.05, 0.01, 0.001)
EXCLUDE_RECENT = 26
MIN_4WK_CASES = 5
CALIBRATION_START = pd.Timestamp("2014-01-01")
SIM_K = (0.5, 1, 2, 4, 8)  # 0.5 and 1 added after k >= 2 saturated for the ML detectors
SIM_REPS = 100
SIM_WINDOW = (pd.Timestamp("2016-01-25"), pd.Timestamp("2016-11-14"))

COLORS = {"seasonal_naive": "#257de0", "farrington": "#f47230", "ridge": "#00b894", "gbm": "#f2a600"}
LABELS = {"seasonal_naive": "Seasonal naive", "farrington": "Farrington-flexible",
          "ridge": "Ridge", "gbm": "Gradient boosting"}
INK, INK_2, GRID, SURGE = "#191919", "#666666", "#e6e6e6", "#fde2e2"

warnings.filterwarnings("ignore")
log = logging.getLogger("surveillance_model")


# --------------------------------------------------------------------------- #
# Thresholds
# --------------------------------------------------------------------------- #
def nb_upper(mu: np.ndarray | float, phi: float, alpha: float) -> np.ndarray:
    """Upper (1-alpha) quantile of NB(mean=mu, var=phi*mu); Poisson when phi <= 1."""
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-8)
    if phi <= 1.0 + 1e-9:
        return stats.poisson.ppf(1 - alpha, mu)
    r = mu / (phi - 1.0)
    return stats.nbinom.ppf(1 - alpha, r, r / (r + mu))


def nb2_upper(mu: np.ndarray | float, theta: float, alpha: float) -> np.ndarray:
    """Upper (1-alpha) quantile of NB2(mean=mu, var=mu + mu^2/theta)."""
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-8)
    return stats.nbinom.ppf(1 - alpha, theta, theta / (theta + mu))


def nb2_theta(y, mu) -> float:
    """Method-of-moments NB2 size: sum(mu^2) / sum((y - mu)^2 - mu)."""
    mu = np.maximum(np.asarray(mu, float), 1e-8)
    excess = float(np.sum((np.asarray(y, float) - mu) ** 2 - mu))
    return float(np.sum(mu ** 2) / excess) if excess > 0 else 1e6


def alert_rule(y: np.ndarray, upper: np.ndarray, last4: np.ndarray) -> np.ndarray:
    """Alert when the observed count exceeds the upper bound and >5 cases in the last 4 weeks."""
    return (np.asarray(y) > np.asarray(upper)) & (np.asarray(last4) > MIN_4WK_CASES)


def last4_sum(y: pd.Series) -> np.ndarray:
    return y.rolling(4, min_periods=1).sum().to_numpy()


# --------------------------------------------------------------------------- #
# Farrington-flexible
# --------------------------------------------------------------------------- #
def seasonal_period(hist_woy: np.ndarray, target_woy: int) -> np.ndarray:
    """10-level factor: 0 = 7-week window centred on the target week; 1-9 = 5-week blocks."""
    d = (hist_woy - target_woy) % 52
    period = np.zeros(len(d), dtype=int)
    rest = (d >= 4) & (d <= 48)
    period[rest] = 1 + (d[rest] - 4) // 5
    return period


def _fit_glm(y, X, w):
    model = sm.GLM(y, X, family=sm.families.Poisson(), var_weights=w)
    res = model.fit()
    mu = res.fittedvalues
    dof = max(len(y) - X.shape[1], 1)
    phi = max(1.0, float(np.sum(w * (y - mu) ** 2 / np.maximum(mu, 1e-8)) / dof))
    return res, phi


def farrington_week(y_hist: np.ndarray, woy_hist: np.ndarray, t_hist: np.ndarray,
                    woy_t: int, t: int, alpha: float, reweight: bool = True) -> dict:
    """Expected count, dispersion and upper threshold for one target week."""
    period = seasonal_period(woy_hist, woy_t)
    dummies = np.zeros((len(period), 9))
    for k in range(1, 10):
        dummies[:, k - 1] = period == k
    keep_cols = dummies.any(axis=0)
    dummies = dummies[:, keep_cols]
    time_c = (t_hist - t_hist.mean()) / 52.0
    t_target = (t - t_hist.mean()) / 52.0

    def design(with_trend: bool):
        cols = [np.ones(len(y_hist))] + ([time_c] if with_trend else []) + [dummies[:, i] for i in range(dummies.shape[1])]
        return np.column_stack(cols)

    def x_target(with_trend: bool):
        return np.array([1.0] + ([t_target] if with_trend else []) + [0.0] * dummies.shape[1])

    w = np.ones(len(y_hist))
    trend = True
    for it in range(2 if reweight else 1):
        X = design(trend)
        res, phi = _fit_glm(y_hist, X, w)
        if trend:
            se = res.bse[1] * np.sqrt(phi)
            p = 2 * stats.norm.sf(abs(res.params[1] / se)) if se > 0 else 1.0
            mu_t = float(np.exp(x_target(True) @ res.params))
            if p >= 0.05 or mu_t > y_hist.max():
                trend = False
                X = design(False)
                res, phi = _fit_glm(y_hist, X, w)
        if it == 0 and reweight:
            mu = np.maximum(res.fittedvalues, 1e-8)
            s = 1.5 * (y_hist ** (2 / 3) - mu ** (2 / 3)) / (np.sqrt(phi) * mu ** (1 / 6))
            w = np.where(s > 2.58, 1.0 / np.maximum(s, 1e-8) ** 2, 1.0)
            w = w * len(w) / w.sum()
    mu_t = float(np.exp(x_target(trend) @ res.params))
    return {"expected": mu_t, "phi": phi, "trend": trend, "upper": float(nb_upper(mu_t, phi, alpha))}


def farrington_series(panel: pd.DataFrame, target_idx: list[int], alpha: float,
                      cases: np.ndarray | None = None) -> pd.DataFrame:
    """Prospective Farrington-flexible run for the given row indices of the weekly panel."""
    y = panel["cases"].to_numpy(dtype=float) if cases is None else np.asarray(cases, dtype=float)
    woy = panel["epi_week"].to_numpy()
    out = []
    for t in target_idx:
        hist = np.arange(0, t - EXCLUDE_RECENT)
        hist = hist[~np.isnan(y[hist])]
        r = farrington_week(y[hist], woy[hist], hist, int(woy[t]), t, alpha)
        out.append({"idx": t, **r})
    return pd.DataFrame(out).set_index("idx")


# --------------------------------------------------------------------------- #
# ML forecasters
# --------------------------------------------------------------------------- #
COUNT_PREFIXES = ("lag_", "roll_", "neighbour_")


def model_matrix(df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """Count-valued features on log1p scale (they enter a log-link model); harmonics unchanged."""
    X = df[feats].astype(float).copy()
    for c in feats:
        if c.startswith(COUNT_PREFIXES):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X.to_numpy()


def make_model(kind: str):
    if kind == "ridge":
        return Pipeline([("scale", StandardScaler()),
                         ("ridge", RidgeCV(alphas=np.logspace(-2, 3, 21), cv=TimeSeriesSplit(4)))])
    if kind == "gbm":
        return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=300, max_depth=3,
                                             min_samples_leaf=10, l2_regularization=1.0, random_state=SEED)
    raise ValueError(kind)


def fit_predict(kind: str, X_tr, y_tr, X_te) -> np.ndarray:
    m = make_model(kind)
    if kind == "ridge":
        m.fit(X_tr, np.log1p(y_tr))
        return np.clip(np.expm1(m.predict(X_te)), 0, None)
    m.fit(X_tr, y_tr)
    return np.clip(m.predict(X_te), 0, None)


def oof_predictions(kind: str, X, y, n_splits: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Expanding-window out-of-fold predictions within the training period."""
    pred = np.full(len(y), np.nan)
    for tr, te in TimeSeriesSplit(n_splits).split(X):
        pred[te] = fit_predict(kind, X[tr], y[tr], X[te])
    mask = ~np.isnan(pred)
    return pred, mask


def temporal_split(panel: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test frames with complete features; test strictly after train."""
    ok = panel[feats + ["cases"]].notna().all(axis=1)
    train = panel[ok & (panel.split == "train")]
    test = panel[ok & (panel.split == "test")]
    assert train["date"].max() < test["date"].min(), "temporal leakage: train overlaps test"
    return train, test


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def forecast_metrics(y, pred) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    pos = y >= 1
    return {"mae": float(np.mean(np.abs(y - pred))),
            "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "mape_pct_weeks_with_cases": float(100 * np.mean(np.abs(y[pos] - pred[pos]) / y[pos])),
            "weeks": int(len(y))}


def alert_metrics(alerts: np.ndarray, surge: np.ndarray, event_id: np.ndarray) -> dict:
    alerts, surge = np.asarray(alerts, bool), np.asarray(surge, bool)
    tp = int(np.sum(alerts & surge)); fp = int(np.sum(alerts & ~surge)); fn = int(np.sum(~alerts & surge))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    events = [e for e in np.unique(event_id) if e > 0]
    detected, delays = 0, []
    for e in events:
        idx = np.where(event_id == e)[0]
        hit = np.where(alerts[idx])[0]
        if len(hit):
            detected += 1
            delays.append(int(hit[0]))
    return {"week_precision": prec, "week_recall": rec, "week_f1": f1,
            "alert_weeks": int(alerts.sum()), "true_alert_weeks": tp, "false_alert_weeks": fp,
            "surge_weeks": int(surge.sum()), "events": len(events), "events_detected": detected,
            "event_recall": detected / len(events) if events else None,
            "median_delay_weeks": float(np.median(delays)) if delays else None}


def choose_alpha(y, expected_by_alpha: dict, upper_by_alpha: dict, last4, surge) -> tuple[float, dict]:
    grid = {}
    for a in ALPHAS:
        al = alert_rule(y, upper_by_alpha[a], last4)
        m = alert_metrics(al, surge, np.zeros(len(y), int))
        grid[str(a)] = {"precision": m["week_precision"], "recall": m["week_recall"], "f1": m["week_f1"],
                        "alert_weeks": m["alert_weeks"]}
    best = max(ALPHAS, key=lambda a: (grid[str(a)]["f1"], -a))
    return best, grid


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def inject_outbreak(cases: np.ndarray, start: int, total: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Add `total` cases spread from `start` with lognormal(0, 0.5) week offsets (Noufaily et al.)."""
    y = cases.copy()
    offsets = np.minimum(np.floor(rng.lognormal(0.0, 0.5, size=total)).astype(int), 8)
    weeks = np.zeros(len(y), bool)
    for o in offsets:
        if start + o < len(y):
            y[start + o] += 1
            weeks[start + o] = True
    return y, weeks


def simulation_study(panel, feats, models, phis, alphas, neighbours, rng) -> dict:
    base = panel["cases"].to_numpy(float)
    sd = float(panel.loc[(panel.split == "train") & (panel.reference_surge == 0), "cases"].std())
    starts = np.where((panel["date"] >= SIM_WINDOW[0]) & (panel["date"] <= SIM_WINDOW[1]))[0]
    results = {}

    def detect(y_series: np.ndarray, idx: list[int]) -> dict[str, bool]:
        """Does each detector alert in any of the weeks `idx` when the observed series is `y_series`?"""
        l4 = pd.Series(y_series).rolling(4, min_periods=1).sum().to_numpy()
        out = {}
        far = farrington_series(panel, idx, alphas["farrington"], cases=y_series)
        out["farrington"] = bool(np.any(alert_rule(y_series[idx], far["upper"].to_numpy(), l4[idx])))
        feat_panel = build_features(pd.DataFrame({"date": panel["date"], "cases": y_series}), neighbours)
        X = model_matrix(feat_panel.loc[idx], feats)
        for kind in ("ridge", "gbm"):
            mu = models[kind].predict(X) if kind == "gbm" else np.expm1(models[kind].predict(X))
            up = nb2_upper(np.clip(mu, 0, None), phis[kind], alphas[kind])
            out[kind] = bool(np.any(alert_rule(y_series[idx], up, l4[idx])))
        return out

    for k in SIM_K:
        det = {d: 0 for d in ("farrington", "ridge", "gbm")}
        null = {d: 0 for d in det}
        for _ in range(SIM_REPS):
            start = int(rng.choice(starts))
            total = max(1, int(rng.poisson(k * sd)))
            y_sim, weeks = inject_outbreak(base, start, total, rng)
            idx = np.where(weeks)[0].tolist()
            for d, hit in detect(y_sim, idx).items():
                det[d] += hit
            # Same weeks without the injected outbreak: alerts that would fire anyway.
            for d, hit in detect(base, idx).items():
                null[d] += hit
        results[f"k={k}"] = {"outbreak_size_mean": round(k * sd, 1),
                             **{f"pod_{d}": det[d] / SIM_REPS for d in det},
                             **{f"null_alert_rate_{d}": null[d] / SIM_REPS for d in det}}
    return {"baseline_sd_weekly_cases": sd, "replicates_per_k": SIM_REPS,
            "start_window": [str(SIM_WINDOW[0].date()), str(SIM_WINDOW[1].date())],
            "note": "pod = share of replicates with an alert during the injected outbreak weeks; "
                    "null_alert_rate = share alerting in the same weeks without any injection",
            "results": results}


# --------------------------------------------------------------------------- #
# Annual
# --------------------------------------------------------------------------- #
def annual_flags(years: np.ndarray, y: np.ndarray, alpha: float = 0.01, window: int = 10) -> pd.DataFrame:
    rows = []
    for i in range(window, len(years)):
        hy, hx = y[i - window:i], years[i - window:i]
        ok = ~np.isnan(hy)
        if ok.sum() < 6 or np.isnan(y[i]):
            continue
        X = np.column_stack([np.ones(ok.sum()), (hx[ok] - hx[ok].mean()) / 10])
        res = sm.GLM(hy[ok], X, family=sm.families.Poisson()).fit()
        mu_h = res.fittedvalues
        phi = max(1.0, float(np.sum((hy[ok] - mu_h) ** 2 / mu_h) / max(ok.sum() - 2, 1)))
        mu = float(np.exp(np.array([1.0, (years[i] - hx[ok].mean()) / 10]) @ res.params))
        mu = min(mu, float(np.nanmax(hy)) * 1.5)  # avoid runaway trend extrapolation
        up = float(nb_upper(mu, phi, alpha))
        rows.append({"year": int(years[i]), "observed": float(y[i]), "expected": mu, "upper": up,
                     "flag": bool(y[i] > up)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _shade_events(ax, panel):
    for _, g in panel[panel.event_id > 0].groupby("event_id"):
        ax.axvspan(g["date"].min() - pd.Timedelta(days=3), g["date"].max() + pd.Timedelta(days=4),
                   color=SURGE, lw=0, zorder=0)


def plot_trends(panel, far_all, alerts, measles, path):
    fig, axes = plt.subplots(3, 1, figsize=(13, 13), dpi=200, gridspec_kw={"height_ratios": [1, 1.2, 1]})
    ax = axes[0]
    _shade_events(ax, panel)
    ax.plot(panel["date"], panel["cases"] + 1, color=INK, lw=1.4, label="Reported weekly cases")
    ax.set_yscale("log")
    ax.axvline(panel.loc[panel.split == "test", "date"].min(), color=INK_2, ls="--", lw=1)
    ax.text(panel.loc[panel.split == "test", "date"].min(), 0.9, "  test period", color=INK_2, fontsize=9,
            transform=ax.get_xaxis_transform())
    ax.set_ylabel("Cases + 1 (log scale)")
    ax.set_title("Nigeria weekly cholera cases 2012-2017 (HDX regional cholera platform); "
                 "shaded = reference outbreak events", loc="left", color=INK, fontsize=11)
    _style(ax)

    ax = axes[1]
    test = panel[panel.split == "test"]
    _shade_events(ax, test)
    ax.plot(test["date"], test["cases"], color=INK, lw=1.6, label="Reported cases")
    ft = far_all.loc[test.index]
    ax.plot(test["date"], ft["expected"], color=COLORS["farrington"], lw=2, ls="--", label="Farrington expected")
    ax.plot(test["date"], ft["upper"], color=COLORS["farrington"], lw=2, label="Farrington alert threshold")
    y_top = test["cases"].max()
    for j, (key, marker) in enumerate((("farrington", "v"), ("gbm", "o"), ("ridge", "s"))):
        a = alerts[key].loc[test.index]
        ax.scatter(test.loc[a, "date"], np.full(a.sum(), y_top * (1.08 + 0.06 * j)), marker=marker, s=34,
                   color=COLORS[key], edgecolor="white", linewidth=1, zorder=5, label=f"{LABELS[key]} alert")
    ax.set_ylabel("Weekly cases")
    ax.set_title("Test period 2016-2017: prospective thresholds and alerts", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    _style(ax)

    ax = axes[2]
    ax.plot(measles["year"], measles["cases"], color=INK, lw=1.6, marker="o", ms=3, label="Reported measles cases")
    fl = measles.dropna(subset=["upper"])
    ax.plot(fl["year"], fl["upper"], color=COLORS["farrington"], lw=2, label="Prospective 99% threshold (prior 10 y)")
    f = fl[fl["flag"]]
    ax.scatter(f["year"], f["cases"], s=60, color=COLORS["farrington"], edgecolor="white", zorder=5,
               label="Flagged epidemic year")
    ax.set_yscale("log")
    ax.set_ylabel("Cases (log scale)")
    ax.set_title("Nigeria annual measles cases 1974-2025 (WHO GHO) with prospective epidemic threshold",
                 loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_residuals(test, preds, path):
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), dpi=200, sharex=True)
    ax = axes[0]
    _shade_events(ax, test)
    ax.plot(test["date"], test["cases"], color=INK, lw=2, label="Observed")
    for key in ("seasonal_naive", "farrington", "ridge", "gbm"):
        ax.plot(test["date"], preds[key], color=COLORS[key], lw=1.6, label=LABELS[key])
    ax.set_ylabel("Weekly cases")
    ax.set_title("One-week-ahead forecasts vs observed (test 2016-2017)", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper left")
    _style(ax)
    ax = axes[1]
    _shade_events(ax, test)
    ax.axhline(0, color=INK_2, lw=1)
    for key in ("seasonal_naive", "farrington", "ridge", "gbm"):
        r = (test["cases"].to_numpy() - preds[key]) / np.sqrt(np.maximum(preds[key], 1.0))
        ax.plot(test["date"], r, color=COLORS[key], lw=1.4, marker="o", ms=2.5, label=LABELS[key])
    ax.set_ylabel("Pearson residual (obs - pred) / sqrt(pred)")
    ax.set_title("Residuals: large positive spikes = surges the forecaster did not anticipate",
                 loc="left", color=INK, fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _round(o, nd=4):
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v, nd) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def run(processed: Path = PROCESSED_DIR, reports: Path = REPORTS_DIR, simulate: bool = True) -> dict:
    rng = np.random.default_rng(SEED)
    panel = pd.read_parquet(processed / "nigeria_surveillance_panel.parquet").sort_values("date").reset_index(drop=True)
    weekly = pd.read_parquet(processed / "regional_cholera_weekly.parquet")
    annual = pd.read_parquet(processed / "nigeria_annual_indicators.parquet")
    neighbours = weekly[weekly.iso3.isin(["NER", "CMR", "TCD", "BEN"])][["date", "iso3", "cases"]]
    feats = feature_columns(panel)
    train, test = temporal_split(panel, feats)
    y_all = panel["cases"].to_numpy(float)
    l4_all = last4_sum(panel["cases"])
    surge_all = panel["reference_surge"].to_numpy(bool)

    # ---------- calibration (training period only) ----------
    cal_idx = panel.index[(panel.date >= CALIBRATION_START) & (panel.split == "train")].tolist()
    far_cal = {a: farrington_series(panel, cal_idx, a) for a in ALPHAS}
    alpha_far, grid_far = choose_alpha(y_all[cal_idx], None, {a: far_cal[a]["upper"].to_numpy() for a in ALPHAS},
                                       l4_all[cal_idx], surge_all[cal_idx])
    X_tr, y_tr = model_matrix(train, feats), train["cases"].to_numpy(float)
    X_te, y_te = model_matrix(test, feats), test["cases"].to_numpy(float)
    models, phis, alphas, grids = {}, {}, {"farrington": alpha_far}, {"farrington": grid_far}
    for kind in ("ridge", "gbm"):
        oof, mask = oof_predictions(kind, X_tr, y_tr)
        phis[kind] = nb2_theta(y_tr[mask], oof[mask])
        tr_idx = train.index[mask]
        uppers = {a: nb2_upper(oof[mask], phis[kind], a) for a in ALPHAS}
        alphas[kind], grids[kind] = choose_alpha(y_tr[mask], None, uppers, l4_all[tr_idx], surge_all[tr_idx])
        m = make_model(kind)
        m.fit(X_tr, np.log1p(y_tr) if kind == "ridge" else y_tr)
        models[kind] = m
    log.info("Calibrated alpha: %s", alphas)

    # ---------- test period ----------
    far_test = farrington_series(panel, test.index.tolist(), alphas["farrington"])
    preds = {"seasonal_naive": test["lag_52"].to_numpy(float),
             "farrington": far_test["expected"].to_numpy(),
             "ridge": np.clip(np.expm1(models["ridge"].predict(X_te)), 0, None),
             "gbm": np.clip(models["gbm"].predict(X_te), 0, None)}
    uppers = {"farrington": far_test["upper"].to_numpy(),
              "ridge": nb2_upper(preds["ridge"], phis["ridge"], alphas["ridge"]),
              "gbm": nb2_upper(preds["gbm"], phis["gbm"], alphas["gbm"])}
    l4_te = l4_all[test.index]
    surge_te = test["reference_surge"].to_numpy(bool)
    ev_te = test["event_id"].to_numpy()
    alerts_te = {k: alert_rule(y_te, uppers[k], l4_te) for k in uppers}
    fm = {k: forecast_metrics(y_te, preds[k]) for k in preds}
    am = {k: alert_metrics(alerts_te[k], surge_te, ev_te) for k in alerts_te}
    quiet_2016 = (test["year"] == 2016).to_numpy()
    for k in am:
        am[k]["false_alerts_2016"] = int(alerts_te[k][quiet_2016].sum())
    for k in fm:
        log.info("%-15s MAE %.1f RMSE %.1f MAPE %.0f%%", k, fm[k]["mae"], fm[k]["rmse"], fm[k]["mape_pct_weeks_with_cases"])
    for k in am:
        log.info("%-15s alerts %d  week P %.2f R %.2f  events %d/%d", k, am[k]["alert_weeks"],
                 am[k]["week_precision"] or 0, am[k]["week_recall"] or 0, am[k]["events_detected"], am[k]["events"])

    sim = simulation_study(panel, feats, models, phis, alphas, neighbours, rng) if simulate else None
    if sim:
        log.info("Simulation POD: %s", json.dumps(sim["results"]))

    # ---------- annual ----------
    ann = annual.sort_values("year")
    measles_flags = annual_flags(ann["year"].to_numpy(), ann["measles_cases"].to_numpy(float))
    chol_flags = annual_flags(ann["year"].to_numpy(), ann["cholera_deaths"].to_numpy(float))
    measles = ann[["year"]].assign(cases=ann["measles_cases"]).merge(measles_flags[["year", "upper", "flag"]],
                                                                    on="year", how="left").dropna(subset=["cases"])
    measles["flag"] = measles["flag"].fillna(False).astype(bool)

    # ---------- plots ----------
    reports.mkdir(parents=True, exist_ok=True)
    alerts_series = {k: pd.Series(v, index=test.index) for k, v in alerts_te.items()}
    plot_trends(panel, far_test, alerts_series, measles, reports / "outbreak_detection_trends.png")
    plot_residuals(test, preds, reports / "forecast_residuals.png")

    cfr = ann[["year", "cholera_cases", "cholera_deaths", "cholera_cfr_pct", "cholera_cfr_reported"]].dropna(
        subset=["cholera_cases"])
    metrics = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"weekly_series": "Nigeria reported cholera cases, HDX regional cholera platform 2012-2017",
                 "weeks_total": int(len(panel)), "train": [str(train.date.min().date()), str(train.date.max().date())],
                 "test": [str(test.date.min().date()), str(test.date.max().date())],
                 "train_weeks_with_complete_features": int(len(train)), "test_weeks": int(len(test)),
                 "features": feats, "reference_surge_threshold": float(panel.attrs.get("threshold", np.nan))
                 if panel.attrs else None},
        "settings": {"alpha_grid": list(ALPHAS), "farrington_exclude_recent_weeks": EXCLUDE_RECENT,
                     "alert_min_cases_last_4_weeks": MIN_4WK_CASES, "seed": SEED},
        "calibration": {"selected_alpha": alphas, "training_grid": grids, "ml_nb2_theta": phis,
                        "farrington_calibration_weeks": len(cal_idx)},
        "forecast_test": fm,
        "alerts_test": am,
        "simulation": sim,
        "annual": {
            "measles_flagged_years": measles_flags.loc[measles_flags.flag, "year"].tolist(),
            "measles_years_evaluated": int(len(measles_flags)),
            "cholera_deaths_flagged_years": chol_flags.loc[chol_flags.flag, "year"].tolist(),
            "cholera_deaths_years_evaluated": int(len(chol_flags)),
            "cholera_cfr_by_year": cfr.to_dict(orient="records"),
        },
    }
    metrics["data"].pop("reference_surge_threshold")
    (reports / "surveillance_metrics.json").write_text(json.dumps(_round(metrics), indent=2))
    return metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Farrington-flexible + ML outbreak detection for Nigeria cholera")
    p.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    p.add_argument("--no-simulation", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.processed, args.reports, simulate=not args.no_simulation)
    log.info("Wrote reports/surveillance_metrics.json and charts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
