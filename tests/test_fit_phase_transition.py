import numpy as np
import pandas as pd
import pytest

from py_files.fit_phase_transition import fit_branch, parse_window_spec, run, transition_model


def test_transition_model_midpoint_and_baseline():
    # at T = Tc the erf term is 0, so I(Tc) = exp(-a*Tc)/2 + baseline
    y = transition_model(np.array([800.0]), a=0.001, tc=800.0, sigma=15.0, baseline=0.05)
    assert np.isclose(y[0], np.exp(-0.8) / 2 + 0.05)
    # far below Tc the erf term -> -1, so I -> exp(-a*T) + baseline
    y_cold = transition_model(np.array([0.0]), a=0.0, tc=800.0, sigma=15.0, baseline=0.05)
    assert np.isclose(y_cold[0], 1.0 + 0.05)
    # far above Tc the erf term -> +1, so I -> baseline
    y_hot = transition_model(np.array([2000.0]), a=0.0, tc=800.0, sigma=15.0, baseline=0.05)
    assert np.isclose(y_hot[0], 0.05)


def test_fit_branch_recovers_synthetic_parameters():
    rng = np.random.default_rng(1)
    t = np.linspace(450, 850, 81)
    a_true, tc_true, sigma_true, base_true = 5e-4, 805.0, 18.0, 0.03
    y = transition_model(t, a_true, tc_true, sigma_true, base_true) + rng.normal(0, 0.002, t.size)
    fit = fit_branch(t, y, normalize=False)
    assert fit["accepted"]
    assert abs(fit["Tc_C"] - tc_true) < 5
    assert abs(fit["sigma_C"] - sigma_true) < 5
    assert abs(fit["a_per_C"] - a_true) < 5e-4
    assert abs(fit["baseline"] - base_true) < 0.01


def test_fit_branch_window_recovers_sharp_step_on_gradual_decline():
    # regression: full-range fits smear the erf into the gradual decline (broad sigma);
    # the windowed fit must recover the sharp late step
    rng = np.random.default_rng(3)
    t = np.linspace(450, 850, 81)
    slow = np.exp(-0.0015 * (t - 450.0))  # gradual decline 1.0 -> ~0.55
    step = 0.5 * (1 - __import__("scipy.special", fromlist=["erf"]).erf((t - 790.0) / (np.sqrt(2) * 12.0)))
    y = 0.9 * slow * step + 0.02 + rng.normal(0, 0.005, t.size)
    fit = fit_branch(t, y, normalize=True, window_halfwidth=60.0)
    assert fit["accepted"]
    assert abs(fit["Tc_C"] - 790.0) < 5
    assert fit["sigma_C"] < 30  # not the broad full-range solution


def test_fit_branch_explicit_window_override():
    t = np.linspace(450, 850, 81)
    y = transition_model(t, 5e-4, 790.0, 15.0, 0.02)
    fit = fit_branch(t, y, window_low=550.0, window_high=850.0)
    assert fit["explicit_window"]
    assert fit["window_low_C"] == 550.0 and fit["window_high_C"] == 850.0
    assert abs(fit["Tc_C"] - 790.0) < 5
    assert parse_window_spec("p2.49_shoulder:550:850") == ("p2.49_shoulder", 550.0, 850.0)
    with pytest.raises(ValueError, match="PEAK:LOW:HIGH"):
        parse_window_spec("p3.22:550")
    with pytest.raises(ValueError, match="LOW < HIGH"):
        parse_window_spec("p3.22:850:550")


def test_fit_branch_normalized_avoids_raw_scale_degeneracy():
    # raw-scale data (max ~4e-3) must not drive `a` huge / sigma tiny when normalized
    rng = np.random.default_rng(2)
    t = np.linspace(450, 850, 81)
    y = 0.004 * transition_model(t, 5e-4, 805.0, 18.0, 0.0) + rng.normal(0, 2e-5, t.size)
    fit = fit_branch(t, y, normalize=True)
    assert fit["accepted"]
    assert abs(fit["Tc_C"] - 805.0) < 5
    assert fit["a_per_C"] < 0.005  # not the degenerate scale-absorbing corner
    assert fit["sigma_C"] > 5
    assert np.isclose(fit["scale"], np.nanmax(np.abs(y)))


def test_fit_branch_no_exp_recovers_erf_step():
    from py_files.fit_phase_transition import erf_step_model

    rng = np.random.default_rng(3)
    t = np.linspace(450, 850, 81)
    y = erf_step_model(t, 0.003, 790.0, 15.0, 2e-4) + rng.normal(0, 2e-5, t.size)
    fit = fit_branch(t, y, normalize=False, use_exp=False, window_halfwidth=60.0)
    assert fit["accepted"]
    assert fit["a_per_C"] == 0.0 and not fit["use_exp"]
    assert abs(fit["Tc_C"] - 790.0) < 5
    assert abs(fit["sigma_C"] - 15.0) < 5
    assert abs(fit["amplitude"] - 0.003) < 5e-4


def _long_csv(tmp_path, peaks=("p3.22", "p3.63")):
    rows = []
    for peak in peaks:
        for branch, tt in (("heating", np.linspace(450, 850, 41)), ("cooling", np.linspace(845, 450, 40))):
            tc = 800.0 if peak == "p3.22" else 780.0
            for i, t in enumerate(tt):
                v = transition_model(np.array([t]), 5e-4, tc, 20.0, 0.02)[0]
                rows.append({"frame_index": i, "temperature_c": t, "branch": branch, "region": "region2",
                             "peak": peak, "integrated_intensity": v})
    path = tmp_path / "integrated_intensity_long.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_run_fits_requested_peaks_and_writes_outputs(tmp_path):
    csv_path = _long_csv(tmp_path, peaks=("p3.22", "p3.63"))
    out_dir = tmp_path / "phase_transition_analysis"
    out = run(csv_path, out_dir, peaks=("p3.22", "p3.63"))
    assert (out_dir / "transition_fits.csv").exists()
    assert (out_dir / "phase_transition_heating_with_baseline.png").exists()
    assert (out_dir / "phase_transition_cooling_with_baseline.png").exists()
    assert set(out["peak"]) == {"p3.22", "p3.63"}
    assert set(out["branch"]) == {"heating", "cooling"}
    p322 = out[(out.peak == "p3.22") & (out.branch == "heating")].iloc[0]
    assert abs(p322["Tc_C"] - 800.0) < 5
    p363 = out[(out.peak == "p3.63") & (out.branch == "heating")].iloc[0]
    assert abs(p363["Tc_C"] - 780.0) < 5


def test_run_rejects_missing_peak(tmp_path):
    csv_path = _long_csv(tmp_path, peaks=("p3.22",))
    with pytest.raises(ValueError, match="not found"):
        run(csv_path, tmp_path / "out", peaks=("p9.99",))


def test_run_rejects_wide_csv(tmp_path):
    wide = tmp_path / "wide.csv"
    wide.write_text("frame_index,temperature_c,branch,region,p3.22\n0,455,heating,region2,0.1\n")
    with pytest.raises(ValueError, match="LONG"):
        run(wide, tmp_path / "out")
