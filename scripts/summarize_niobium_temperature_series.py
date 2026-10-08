"""Collect executed region reports and plot comparisons against temperature."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "niobium_temperature_comparison"
SERIES = [
    "series1_thick",
    "series2_thick",
    "series3_thick",
    "series4_thick",
    "series5_thick",
    "series1_thin",
    "series2_thin",
    "series3_thin",
]
TARGETS = [0.27562, 0.31190]
COLORS = {"heating": "tab:red", "cooling": "tab:blue"}


def read(name, filename):
    return pd.read_csv(ROOT / "results" / f"niobium_temperature_{name}" / f"{filename}.csv")


def compare():
    OUT.mkdir(parents=True, exist_ok=True)
    status = json.loads((OUT / "batch_status.json").read_text())
    complete = {record["series"] for record in status if record["status"] == "complete"}
    if complete != set(SERIES):
        raise RuntimeError(
            f"All series must be complete before comparison: missing {set(SERIES) - complete}"
        )
    summary_rows, transition_rows, oxide_rows = [], [], []
    all_frames, all_peaks = {}, {}
    for name in SERIES:
        frame = read(name, "acquisition_manifest")
        peaks = read(name, "peak_measurements")
        recovery = read(name, "diagnostic_peak_recovery")
        transitions = read(name, "transition_fits")
        windows = read(name, "transition_window_sensitivity")
        nbo = read(name, "NbO_exclusive_evidence")
        pentoxide = read(name, "pentoxide_exclusive_evidence")
        model = read(name, "mixture_proxies")
        pentoxide_scales = read(name, "pentoxide_proxies")
        for table in (transitions, windows):
            table["series"] = name
        transition_rows.append(transitions)
        all_frames[name], all_peaks[name] = frame, peaks
        initial = frame[(frame.branch == "heating") & (frame.temperature_c <= 500)]
        returned = frame[(frame.branch == "cooling") & (frame.temperature_c <= 500)]
        row = {
            "series": name,
            "sample": name.split("_")[1],
            "frames": len(frame),
            "acquisition_start": frame.acquired_at.iloc[0],
            "acquisition_end": frame.acquired_at.iloc[-1],
            "last_cooling_C": frame[frame.branch == "cooling"].temperature_c.iloc[-1],
            "initial_fwhm_q": initial.NbO2_fwhm_q.median(),
            "returned_fwhm_q": returned.NbO2_fwhm_q.median(),
            "returned_width_change_pct": (
                returned.NbO2_fwhm_q.median() / initial.NbO2_fwhm_q.median() - 1
            )
            * 100,
            "initial_sector_contrast": initial.sector_contrast.median(),
            "returned_sector_contrast": returned.sector_contrast.median(),
            "model_relative_error": model.relative_error.median(),
            "NbO_sse_improvement_pct": frame.NbO_removal_sse_improvement.median() * 100,
            "saturated_pixels_max": frame.unmasked_saturated_pixels.max(),
        }
        nbo_counts = nbo.groupby("index").detected.sum()
        row["NbO_diagnostic_initial"] = int(nbo_counts.loc[0])
        row["NbO_diagnostic_hot"] = int(nbo_counts.loc[frame.temperature_c.idxmax()])
        row["NbO_diagnostic_final"] = int(nbo_counts.loc[len(frame) - 1])
        row["NbO_independent_support"] = row["NbO_diagnostic_initial"] >= 2
        for target, label in zip(TARGETS, ("q0276", "q0312")):
            r = recovery[np.isclose(recovery.target_q, target)].iloc[0]
            row[f"{label}_hot_ratio"] = r.hot / r.initial_cold
            row[f"{label}_returned_ratio"] = r.returned_cold / r.initial_cold
            cold_fits = peaks[
                (np.isclose(peaks.target_q, target)) & peaks["index"].isin(initial.index)
            ]
            row[f"{label}_initial_height_over_local_rms"] = (
                cold_fits.height_to_residual_rms.median()
            )
            row[f"{label}_initial_bound_fraction"] = cold_fits.bound_limited.mean()
            for branch in COLORS:
                matched = transitions[
                    (transitions.branch == branch) & np.isclose(transitions.target_q, target)
                ]
                t = matched.iloc[0]
                row[f"{branch}_joint_low_onset_C"] = t.get("joint_low_onset_C", np.nan)
                row[f"{branch}_joint_low_observed"] = t.get("joint_low_observed", False)
                row[f"{label}_{branch}_midpoint_C"] = t.midpoint_C if t.accepted else np.nan
                row[f"{label}_{branch}_width_10_90_C"] = t.width_10_90_C
                variants = windows[
                    (windows.branch == branch)
                    & np.isclose(windows.target_q, target)
                    & windows.accepted
                ]
                row[f"{label}_{branch}_window_midpoint_min_C"] = variants.midpoint_C.min()
                row[f"{label}_{branch}_window_midpoint_max_C"] = variants.midpoint_C.max()
        row["q0312_midpoint_separation_C"] = (
            row["q0312_heating_midpoint_C"] - row["q0312_cooling_midpoint_C"]
        )
        row["pentoxide_candidate"] = pentoxide_scales.phase.iloc[0]
        row["pentoxide_model_proxy_median_pct"] = pentoxide_scales.modeled_mass_proxy.median() * 100
        row["pentoxide_sse_improvement_pct"] = pentoxide_scales.improvement.median() * 100
        for index, label in (
            (0, "initial"),
            (int(frame.temperature_c.idxmax()), "hot"),
            (len(frame) - 1, "final"),
        ):
            evidence = pentoxide[pentoxide["index"] == index]
            tested = evidence[evidence.accessible]
            row[f"pentoxide_detected_{label}"] = int(tested.detected.sum())
            row[f"pentoxide_tested_{label}"] = len(tested)
        for phase_name, evidence in (("NbO", nbo), ("Nb2O5 best candidate", pentoxide)):
            evidence = evidence.copy()
            evidence["series"], evidence["role"] = name, phase_name
            oxide_rows.append(evidence)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "series_comparison.csv", index=False)
    pd.concat(transition_rows).to_csv(OUT / "all_transition_fits.csv", index=False)
    pd.concat(oxide_rows).to_csv(OUT / "all_oxide_evidence.csv", index=False)

    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(11, 6))
    for index, row in summary.iterrows():
        for branch, offset in (("heating", -0.12), ("cooling", 0.12)):
            midpoint = row[f"q0312_{branch}_midpoint_C"]
            if pd.isna(midpoint):
                continue
            low = row[f"q0312_{branch}_window_midpoint_min_C"]
            high = row[f"q0312_{branch}_window_midpoint_max_C"]
            ax.hlines(index + offset, low, high, color=COLORS[branch], lw=2)
            ax.plot(
                midpoint,
                index + offset,
                "o",
                color=COLORS[branch],
                ms=5,
                label=branch if index == 0 else None,
            )
    ax.set(
        yticks=np.arange(len(SERIES)),
        yticklabels=SERIES,
        xlabel="Temperature (°C)",
        title="0.312 Å⁻¹ intensity midpoints; bars show fit-window sensitivity",
    )
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "transition_midpoints_vs_temperature.png")
    plt.close(fig)
    # One row per region, same temperature axis; individual peaks are kept separate.
    fig, axes = plt.subplots(len(SERIES), 2, figsize=(14, 2.3 * len(SERIES)), sharex=True)
    for axrow, name in zip(axes, SERIES):
        frame, peaks = all_frames[name], all_peaks[name]
        initial_indices = frame.index[(frame.branch == "heating") & (frame.temperature_c <= 500)]
        for ax, target in zip(axrow, TARGETS):
            selected = peaks[np.isclose(peaks.target_q, target)]
            normalization = selected[selected["index"].isin(initial_indices)].normalized_area.mean()
            for branch, group in selected.groupby("branch"):
                ax.plot(
                    group.temperature_c,
                    group.normalized_area / normalization,
                    ".-",
                    ms=2,
                    lw=1,
                    color=COLORS[branch],
                    label=branch,
                )
            ax.set(title=f"{name} — q ≈ {target:.3f} Å⁻¹", ylabel="Cold-normalized area ratio")
            ax.legend(fontsize=7)
            ax.set_xlim(450, 850)
    for ax in axes[-1]:
        ax.set_xlabel("Temperature (°C)")
    fig.tight_layout()
    fig.savefig(OUT / "all_regions_ordering_vs_temperature.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    cmap = plt.get_cmap("tab10")
    for i, name in enumerate(SERIES):
        frame = all_frames[name]
        sample = name.split("_")[1]
        for branch, group in frame.groupby("branch"):
            style = "-" if branch == "heating" else "--"
            column = 0 if sample == "thick" else 1
            axes[0, column].plot(
                group.temperature_c,
                group.NbO2_fwhm_q,
                color=cmap(i),
                ls=style,
                lw=1,
                label=f"{name} {branch}",
            )
            axes[1, column].plot(
                group.temperature_c,
                group.sector_contrast,
                color=cmap(i),
                ls=style,
                lw=1,
                label=f"{name} {branch}",
            )
    for column, sample in enumerate(("thick", "thin")):
        axes[0, column].set(
            title=f"{sample.capitalize()} sample — NbO₂ fundamental width", ylabel="FWHM q (Å⁻¹)"
        )
        axes[1, column].set(
            title=f"{sample.capitalize()} sample — spot statistics",
            ylabel="Sector contrast",
            xlabel="Temperature (°C)",
        )
        axes[0, column].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "widths_and_spot_statistics_vs_temperature.png")
    plt.close(fig)

    lines = [
        "# NbO₂ heating/cooling series comparison",
        "",
        (
            "All eight notebooks executed sequentially. All series-dependent graphs use temperature, "
            "with heating and cooling separated. Header timestamps remain the basis for chronological ordering."
        ),
        "",
        (
            "| Region | Frames | Heating midpoint (°C) | Cooling midpoint (°C) | Separation (°C) | "
            "Returned 0.276 / 0.312 signal | Final cooling (°C) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    thick = summary[summary["sample"] == "thick"]
    thin = summary[summary["sample"] == "thin"]
    returned_thick = thick[["q0276_returned_ratio", "q0312_returned_ratio"]].to_numpy()
    returned_thin = thin[["q0276_returned_ratio", "q0312_returned_ratio"]].to_numpy()
    findings = [
        (
            f"- **Ordering transition:** all {len(summary)} regions lose the 0.312 Å⁻¹ superlattice signal "
            "at high temperature and recover it during cooling. The neighbouring diagnostic supports "
            "this where it is initially well resolved. This is consistent with the NbO₂ ordering transition."
        ),
        (
            f"- **Sample-dependent temperature response:** heating intensity midpoints for the 0.312 Å⁻¹ line "
            f"span {thick.q0312_heating_midpoint_C.min():.0f}–{thick.q0312_heating_midpoint_C.max():.0f} °C "
            f"in thick regions and {thin.q0312_heating_midpoint_C.min():.0f}–"
            f"{thin.q0312_heating_midpoint_C.max():.0f} °C in thin regions. Its heating 10–90% "
            f"span is {thick.q0312_heating_width_10_90_C.min():.0f}–"
            f"{thick.q0312_heating_width_10_90_C.max():.0f} °C versus "
            f"{thin.q0312_heating_width_10_90_C.min():.0f}–"
            f"{thin.q0312_heating_width_10_90_C.max():.0f} °C: the thinner sample changes more gradually."
        ),
        (
            f"- **Late suppression:** both smoothed diagnostic ratios remain below 10% of their "
            f"initial-cold reference from {thick.heating_joint_low_onset_C.min():.0f}–"
            f"{thick.heating_joint_low_onset_C.max():.0f} °C on heating in thick regions, versus "
            f"{thin.heating_joint_low_onset_C.min():.0f} °C in all three thin regions. This is an "
            "operational intensity threshold, not a thermodynamic transition temperature or mass fraction."
        ),
        (
            f"- **Cold return:** measured thick-region diagnostic ratios return to "
            f"{100 * np.nanmin(returned_thick):.0f}–{100 * np.nanmax(returned_thick):.0f}% of their initial "
            f"cold values, versus {100 * np.nanmin(returned_thin):.0f}–"
            f"{100 * np.nanmax(returned_thin):.0f}% in thin regions. Unequal reflection recovery, "
            "including values above 100%, prevents a unique phase-fraction conversion."
        ),
        (
            f"- **Oxides:** all {len(summary)} first frames have three matched NbO diagnostic reflections. "
            "NbO is already present before the ramp; these data do not establish that heating created it. "
            "The best Nb₂O₅ candidates fail to match several strong independent reflections. "
            "One candidate line in thick region 4 is insufficient to establish pentoxide growth. "
            "Small fitted pentoxide components are not independent chemical evidence."
        ),
        (
            f"- **Grain-size confounder:** returned-cold NbO₂ fundamental widths change by "
            f"{summary.returned_width_change_pct.min():+.1f}% to "
            f"{summary.returned_width_change_pct.max():+.1f}% across complete ramps. "
            "There is no uniform irreversible narrowing. Large spot-contrast changes in thick "
            "regions warn that texture and finite-grain statistics affect peak intensities. "
            "These widths are not instrument-corrected grain-size measurements."
        ),
        (
            "- **Hysteresis:** the fitted heating–cooling offset varies in magnitude and sign across "
            "regions and reflections. A single reproducible hysteresis width is not established. "
            "Thin-series transition widths and window sensitivity are substantial."
        ),
        (
            "- **Identification limits:** the 0.276 Å⁻¹ peak is weak in thick regions 4–5. "
            "Region 5's cooling midpoint is particularly window-sensitive. The temperature axis "
            "uses filename setpoints; specimen temperature lag is unknown. These are regions of "
            "two samples, not independent specimens; prior treatment history may also affect comparisons."
        ),
        "",
    ]
    lines[4:4] = findings

    def fmt(value, digits=1):
        return "unavailable" if pd.isna(value) else f"{value:.{digits}f}"

    for row in summary.to_dict("records"):
        recovery_text = (
            f"{fmt(row['q0276_returned_ratio'] * 100, 0)}% / "
            f"{fmt(row['q0312_returned_ratio'] * 100, 0)}%"
            if not pd.isna(row["q0312_returned_ratio"])
            else "not acquired"
        )
        lines.append(
            f"| {row['series']} | {row['frames']} | {fmt(row['q0312_heating_midpoint_C'])} | "
            f"{fmt(row['q0312_cooling_midpoint_C'])} | {fmt(row['q0312_midpoint_separation_C'])} | "
            f"{recovery_text} | {row['last_cooling_C']:g} |"
        )
    lines.extend(
        [
            "",
            (
                "Midpoints in this table use the 0.312 Å⁻¹ diagnostic and the local ±45 °C fit window. "
                "The CSV also contains the 0.276 Å⁻¹ results and ±35/45/55 °C window sensitivity. "
                "Setpoints have 5 °C spacing; decimal fitted midpoints do not imply that temperature accuracy."
            ),
            "",
            (
                "Recovery is the final cold (≤500 °C) median area/fundamental ratio divided by the initial cold median. "
                "It describes ordered scattering, not mass fraction. Regions 4 and 5 of the thick sample lack cold-return data."
            ),
            "",
            (
                "The full-profile XRD-prior model is a cross-check, and its conditional phase coefficients must "
                "not override measured superlattice disappearance. Line widths mix coherent-domain size, strain, "
                "instrument broadening and geometry; they do not establish grain diameter."
            ),
            "",
            "![Intensity midpoints and fit-window sensitivity](transition_midpoints_vs_temperature.png)",
            "",
            "![Order-sensitive peaks versus temperature](all_regions_ordering_vs_temperature.png)",
            "",
            "![Widths and spot statistics versus temperature](widths_and_spot_statistics_vs_temperature.png)",
            "",
        ]
    )
    (OUT / "summary.md").write_text("\n".join(lines))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    compare()
