"""Tests for temporal leakage, outbreak thresholds and the end-to-end surveillance pipeline.

Unit tests use small synthetic series. Integration tests use the processed Nigeria data and
are skipped only if ``src/preprocess.py`` has not been run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess import build_features, feature_columns, label_surges  # noqa: E402
from surveillance_model import (EXCLUDE_RECENT, alert_rule, farrington_series, farrington_week,  # noqa: E402
                                nb2_upper, nb_upper, run, temporal_split)

PROCESSED = ROOT / "data" / "processed"
PANEL = PROCESSED / "nigeria_surveillance_panel.parquet"
needs_data = pytest.mark.skipif(not PANEL.exists(), reason="run src/preprocess.py first")


def synthetic_series(n=260, seed=0, base=20.0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2012-01-02", periods=n, freq="7D")
    woy = dates.isocalendar().week.to_numpy().astype(int)
    mu = base * (1 + 0.5 * np.sin(2 * np.pi * woy / 52.18))
    return pd.DataFrame({"date": dates, "epi_week": woy, "cases": rng.poisson(mu).astype(float)})


# --------------------------------------------------------------------------- #
# 1. Chronological splits and no future leakage into features
# --------------------------------------------------------------------------- #
def test_features_use_only_past_weeks():
    s = synthetic_series()
    feats_before = build_features(s[["date", "cases"]])
    t = 150
    s_future = s.copy()
    s_future.loc[t:, "cases"] = 10_000.0  # change the present and the future
    feats_after = build_features(s_future[["date", "cases"]])
    cols = feature_columns(feats_before)
    pd.testing.assert_frame_equal(feats_before.loc[:t, cols], feats_after.loc[:t, cols])
    assert feats_after.loc[t + 1, "lag_1"] == 10_000.0  # ...but the next week does see it


def test_lag_and_rolling_alignment():
    s = synthetic_series()
    f = build_features(s[["date", "cases"]])
    t = 100
    assert f.loc[t, "lag_1"] == s.loc[t - 1, "cases"]
    assert f.loc[t, "lag_52"] == s.loc[t - 52, "cases"]
    assert f.loc[t, "roll_mean_4"] == pytest.approx(s.loc[t - 4:t - 1, "cases"].mean())
    assert f.loc[t, "roll_max_13"] == s.loc[t - 13:t - 1, "cases"].max()


def test_neighbour_features_are_lagged():
    s = synthetic_series()
    nb = s[["date"]].assign(iso3="NER", cases=np.arange(len(s), dtype=float))
    f = build_features(s[["date", "cases"]], nb)
    t = 50
    assert f.loc[t, "neighbour_lag_1"] == t - 1
    assert f.loc[t, "neighbour_sum_4"] == sum(range(t - 4, t))


def test_farrington_baseline_ignores_recent_and_future_weeks():
    s = synthetic_series()
    t = 200
    ref = farrington_series(s, [t], 0.01)
    changed = s.copy()
    changed.loc[t - EXCLUDE_RECENT:, "cases"] = 5_000.0  # the latest 26 weeks, the target week and the future
    out = farrington_series(changed, [t], 0.01)
    assert out.loc[t, "expected"] == pytest.approx(ref.loc[t, "expected"])
    assert out.loc[t, "upper"] == ref.loc[t, "upper"]


@needs_data
def test_real_split_is_chronological():
    panel = pd.read_parquet(PANEL).sort_values("date").reset_index(drop=True)
    feats = feature_columns(panel)
    train, test = temporal_split(panel, feats)
    assert train["date"].max() < test["date"].min()
    assert set(train["year"]) <= {2012, 2013, 2014, 2015} and set(test["year"]) == {2016, 2017}
    assert panel["date"].is_monotonic_increasing and panel["date"].is_unique
    first_test = test.index[0]
    assert panel.loc[first_test, "lag_1"] == panel.loc[first_test - 1, "cases"]  # uses last training week only
    assert (panel["date"].diff().dropna() <= pd.Timedelta(days=14)).all()


# --------------------------------------------------------------------------- #
# 2. Alerts fire when incidence exceeds the upper prediction bound
# --------------------------------------------------------------------------- #
def test_alert_rule_threshold_and_minimum_cases():
    upper = np.array([10, 10, 10, 10])
    y = np.array([11, 10, 9, 11])
    last4 = np.array([20, 20, 20, 3])
    assert alert_rule(y, upper, last4).tolist() == [True, False, False, False]


@pytest.mark.parametrize("mu", [1.0, 20.0, 300.0])
def test_upper_bounds_cover_the_mean_and_grow_with_confidence(mu):
    for fn, disp in ((nb_upper, 5.0), (nb2_upper, 2.0)):
        u10, u01 = float(fn(mu, disp, 0.10)), float(fn(mu, disp, 0.01))
        assert u10 >= np.floor(mu) - 1 and u01 >= u10


def test_simulated_surge_above_upper_bound_triggers_alert():
    s = synthetic_series(seed=3)
    y = s["cases"].to_numpy()
    t = 220
    hist = np.arange(0, t - EXCLUDE_RECENT)
    r = farrington_week(y[hist], s["epi_week"].to_numpy()[hist], hist, int(s.loc[t, "epi_week"]), t, 0.01)
    assert r["expected"] == pytest.approx(np.mean(y[hist]), rel=0.6)
    normal, surge = np.floor(r["expected"]), r["upper"] + 25
    last4 = np.array([4 * normal, 3 * normal + surge])
    alerts = alert_rule(np.array([normal, surge]), np.array([r["upper"], r["upper"]]), last4)
    assert alerts.tolist() == [False, True]


def test_injected_outbreak_detected_in_synthetic_series():
    s = synthetic_series(seed=5)
    s.loc[230:232, "cases"] += [150, 220, 90]
    out = farrington_series(s, list(range(225, 236)), 0.01)
    l4 = s["cases"].rolling(4, min_periods=1).sum().to_numpy()
    alerts = alert_rule(s.loc[225:235, "cases"].to_numpy(), out["upper"].to_numpy(), l4[225:236])
    assert alerts[5:8].all()          # the three outbreak weeks
    assert not alerts[:5].any()       # quiet weeks before the outbreak


def test_reference_surge_labelling():
    df = pd.DataFrame({"cases": [0, 100, 0, 100, 100, 0, 100, 0, 0, 100, 100, 100]})
    out = label_surges(df, threshold=50)
    assert out["event_id"].tolist() == [0, 1, 1, 1, 1, 1, 1, 0, 0, 2, 2, 2]  # 1-week gaps bridged


# --------------------------------------------------------------------------- #
# 3. End-to-end on the processed Nigeria dataset
# --------------------------------------------------------------------------- #
@needs_data
def test_end_to_end_pipeline_outputs(tmp_path):
    metrics = run(PROCESSED, tmp_path, simulate=False)
    for name in ("surveillance_metrics.json", "outbreak_detection_trends.png", "forecast_residuals.png"):
        assert (tmp_path / name).stat().st_size > 1000
    saved = json.loads((tmp_path / "surveillance_metrics.json").read_text())
    for model in ("seasonal_naive", "farrington", "ridge", "gbm"):
        m = saved["forecast_test"][model]
        assert m["weeks"] == 104 and np.isfinite(m["mae"]) and m["mae"] >= 0 and m["rmse"] >= m["mae"]
    for det in ("farrington", "ridge", "gbm"):
        a = saved["alerts_test"][det]
        assert a["alert_weeks"] == a["true_alert_weeks"] + a["false_alert_weeks"]
        assert saved["calibration"]["selected_alpha"][det] in saved["settings"]["alpha_grid"]
    assert metrics["data"]["test"][0] > metrics["data"]["train"][1]


@needs_data
def test_predictions_are_valid_and_non_negative():
    import surveillance_model as sm_mod
    panel = pd.read_parquet(PANEL).sort_values("date").reset_index(drop=True)
    feats = feature_columns(panel)
    train, test = temporal_split(panel, feats)
    X_tr, y_tr = sm_mod.model_matrix(train, feats), train["cases"].to_numpy(float)
    X_te = sm_mod.model_matrix(test, feats)
    for kind in ("ridge", "gbm"):
        pred = sm_mod.fit_predict(kind, X_tr, y_tr, X_te)
        assert pred.shape == (len(test),)
        assert np.all(np.isfinite(pred)) and np.all(pred >= 0)
    far = farrington_series(panel, test.index[:10].tolist(), 0.05)
    assert (far["expected"] >= 0).all() and (far["upper"] >= 0).all() and (far["phi"] >= 1).all()
