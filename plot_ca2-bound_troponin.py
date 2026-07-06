#!/usr/bin/env python3
"""
plot_bound_ca_variation.py

Visualize bound Ca2+ concentration time histories saved as a NumPy .npy list/array.

Typical files from your result folder:
    Nr_S1_30_36L_evenly_boundCa_list.npy
    Nr_S1_30_36L_evenly_time_sim.npy
    Nr_S1_30_36L_evenly_time.npy
    Nr_S1_30_36L_evenly_time_exp.npy

This script is designed to be robust to several possible storage formats:
    1. object array/list: [array_mu1, array_mu2, ...]
    2. 2D numeric array: shape = (n_mu, n_time) or (n_time, n_mu)
    3. 1D numeric array: one Ca2+ trace
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt


def load_npy(path: Path):
    """Load a NumPy .npy file with pickle support for object arrays/lists."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return np.load(path, allow_pickle=True)


def as_trace_list(obj) -> list[np.ndarray]:
    """
    Convert loaded boundCa object into a list of 1D traces.

    Returns:
        traces[mu_index] = 1D numpy array over time
    """
    arr0 = np.asarray(obj)

    # Case 1: object array/list of arrays
    if arr0.dtype == object:
        flat = arr0.ravel()
        traces = []
        for item in flat:
            x = np.asarray(item).squeeze()
            if x.size == 0:
                continue
            if x.ndim > 1:
                x = x.reshape(-1)
            traces.append(x.astype(float))
        if not traces:
            raise ValueError("No valid traces found in object array.")
        return traces

    # Case 2: numeric array
    arr = np.asarray(obj, dtype=float).squeeze()

    if arr.ndim == 1:
        return [arr]

    if arr.ndim == 2:
        n0, n1 = arr.shape

        # Usually n_time is much larger than n_mu.
        # If rows are fewer than columns, rows are MUs.
        # If columns are fewer than rows, columns are MUs.
        if n0 <= n1:
            return [arr[i, :].astype(float) for i in range(n0)]
        return [arr[:, i].astype(float) for i in range(n1)]

    raise ValueError(f"Unsupported boundCa array shape: {arr.shape}")


def find_default_time_file(bound_ca_path: Path) -> Optional[Path]:
    """
    Try to infer time file from boundCa filename.

    Example:
        Nr_S1_30_36L_evenly_boundCa_list.npy

    Candidates:
        Nr_S1_30_36L_evenly_time_sim.npy
        Nr_S1_30_36L_evenly_time.npy
        Nr_S1_30_36L_evenly_time_exp.npy
    """
    parent = bound_ca_path.parent
    stem = bound_ca_path.stem

    candidate_stems = []

    if "boundCa_list" in stem:
        base = stem.replace("boundCa_list", "")
        candidate_stems.extend(
            [
                base + "time_sim",
                base + "time",
                base + "time_exp",
            ]
        )

    candidate_stems.extend(
        [
            stem.replace("boundCa", "time_sim"),
            stem.replace("boundCa", "time"),
            stem.replace("boundCa", "time_exp"),
        ]
    )

    for cs in candidate_stems:
        p = parent / f"{cs}.npy"
        if p.exists():
            return p

    time_files = sorted(parent.glob("*time*.npy"))
    if time_files:
        print("Auto-detected time file:", time_files[0])
        return time_files[0]

    return None


def load_time_vector(
    time_path: Optional[Path],
    n_time: int,
    dt: Optional[float] = None,
) -> np.ndarray:
    """
    Load or create a time vector.

    Priority:
        1. explicit time .npy file
        2. dt argument
        3. sample index
    """
    if time_path is not None:
        t = np.asarray(load_npy(time_path)).squeeze().astype(float)
        if t.ndim != 1:
            t = t.reshape(-1)

        if len(t) != n_time:
            print(
                f"WARNING: time length ({len(t)}) != trace length ({n_time}). "
                "The script will crop to the common length."
            )
        return t

    if dt is not None:
        return np.arange(n_time, dtype=float) * dt

    return np.arange(n_time, dtype=float)


def crop_traces_to_common_length(
    traces: list[np.ndarray],
    time: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Crop all traces and time vector to the shortest common length."""
    min_len = min([len(x) for x in traces] + [len(time)])
    traces = [x[:min_len] for x in traces]
    time = time[:min_len]
    return traces, time


def select_mu_indices(n_mu: int, mu_indices: Optional[str], max_mus: int) -> list[int]:
    """
    Select MU indices for line plotting.

    mu_indices format:
        "0,1,2"
        "1:10"
        "0:20:2"

    Uses zero-based indexing.
    """
    if mu_indices is None or mu_indices.strip() == "":
        return list(range(min(n_mu, max_mus)))

    s = mu_indices.strip()
    if ":" in s:
        parts = [p.strip() for p in s.split(":")]
        if len(parts) == 2:
            start, stop = int(parts[0]), int(parts[1])
            step = 1
        elif len(parts) == 3:
            start, stop, step = int(parts[0]), int(parts[1]), int(parts[2])
        else:
            raise ValueError("--mu-indices range must be start:stop or start:stop:step")
        indices = list(range(start, stop, step))
    else:
        indices = [int(x.strip()) for x in s.split(",") if x.strip() != ""]

    return [i for i in indices if 0 <= i < n_mu]


def stack_traces(traces: list[np.ndarray]) -> np.ndarray:
    """Stack traces into a 2D array, cropping to common length."""
    min_len = min(len(x) for x in traces)
    return np.vstack([x[:min_len] for x in traces])


def normalize_for_heatmap(arr: np.ndarray, mode: str) -> np.ndarray:
    """
    Normalize array for heatmap visualization.

    mode:
        none       : raw values
        per_mu_max : each MU divided by its own max
        global_max : whole matrix divided by global max
    """
    x = arr.astype(float).copy()

    if mode == "none":
        return x

    if mode == "global_max":
        m = np.nanmax(np.abs(x))
        if m > 0:
            x /= m
        return x

    if mode == "per_mu_max":
        denom = np.nanmax(np.abs(x), axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        return x / denom

    raise ValueError(f"Unknown heatmap normalization mode: {mode}")


def save_summary_csv(out_csv: Path, traces: list[np.ndarray], time: np.ndarray) -> None:
    """Save peak/mean/area metrics per MU."""
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "mu_index_zero_based",
                "mu_index_one_based",
                "n_samples",
                "time_start",
                "time_end",
                "min_bound_ca",
                "max_bound_ca",
                "mean_bound_ca",
                "std_bound_ca",
                "time_of_peak",
                "auc_trapz",
            ]
        )

        for i, x in enumerate(traces):
            n = min(len(x), len(time))
            xx = x[:n]
            tt = time[:n]
            peak_idx = int(np.nanargmax(xx))
            auc = np.trapz(xx, tt) if len(tt) > 1 else np.nan

            writer.writerow(
                [
                    i,
                    i + 1,
                    n,
                    float(tt[0]) if n else np.nan,
                    float(tt[-1]) if n else np.nan,
                    float(np.nanmin(xx)),
                    float(np.nanmax(xx)),
                    float(np.nanmean(xx)),
                    float(np.nanstd(xx)),
                    float(tt[peak_idx]) if n else np.nan,
                    float(auc),
                ]
            )


def plot_selected_traces(
    traces: list[np.ndarray],
    time: np.ndarray,
    indices: list[int],
    out_path: Path,
    title: str,
    ylabel: str,
    show: bool,
) -> None:
    """Plot selected MU traces on the same axes."""
    plt.figure(figsize=(12, 6))

    for i in indices:
        n = min(len(time), len(traces[i]))
        plt.plot(time[:n], traces[i][:n], linewidth=1.1, label=f"MU {i + 1}")

    plt.xlabel("Time")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    if len(indices) <= 20:
        plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_stacked_traces(
    traces: list[np.ndarray],
    time: np.ndarray,
    indices: list[int],
    out_path: Path,
    title: str,
    ylabel: str,
    show: bool,
) -> None:
    """Plot selected MU traces with vertical offsets."""
    selected = [traces[i] for i in indices]
    if not selected:
        return

    selected_arr = stack_traces(selected)
    amp = np.nanmax(selected_arr) - np.nanmin(selected_arr)
    if amp <= 0:
        amp = 1.0
    offset = amp * 1.15

    plt.figure(figsize=(12, 7))

    for rank, i in enumerate(indices):
        n = min(len(time), len(traces[i]))
        plt.plot(time[:n], traces[i][:n] + rank * offset, linewidth=1.0)
        plt.text(time[0], rank * offset, f"MU {i + 1}", va="bottom", fontsize=8)

    plt.xlabel("Time")
    plt.ylabel(f"{ylabel} + vertical offset")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_heatmap(
    traces: list[np.ndarray],
    time: np.ndarray,
    out_path: Path,
    title: str,
    heatmap_norm: str,
    show: bool,
) -> None:
    """Plot all MU traces as a heatmap."""
    arr = stack_traces(traces)
    time = time[: arr.shape[1]]

    arr_plot = normalize_for_heatmap(arr, heatmap_norm)

    plt.figure(figsize=(12, 7))

    extent = [time[0], time[-1], 1, arr.shape[0]]
    im = plt.imshow(
        arr_plot,
        aspect="auto",
        origin="lower",
        extent=extent,
        interpolation="nearest",
    )

    plt.xlabel("Time")
    plt.ylabel("MU index")
    plt.title(title)
    cbar = plt.colorbar(im)
    if heatmap_norm == "none":
        cbar.set_label("Ca2+-bound Troponin")
    elif heatmap_norm == "global_max":
        cbar.set_label("Ca2+-bound Troponin / global max")
    else:
        cbar.set_label("Ca2+-bound Troponin / MU max")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_summary(
    traces: list[np.ndarray],
    time: np.ndarray,
    out_path: Path,
    title: str,
    show: bool,
) -> None:
    """Plot peak and mean Ca2+-bound Troponin per MU."""
    peaks = []
    means = []
    aucs = []

    for x in traces:
        n = min(len(x), len(time))
        xx = x[:n]
        tt = time[:n]
        peaks.append(np.nanmax(xx))
        means.append(np.nanmean(xx))
        aucs.append(np.trapz(xx, tt) if len(tt) > 1 else np.nan)

    mu = np.arange(1, len(traces) + 1)

    plt.figure(figsize=(12, 6))
    plt.plot(mu, peaks, marker="o", linewidth=1.2, label="Peak")
    plt.plot(mu, means, marker="s", linewidth=1.2, label="Mean")
    plt.xlabel("MU index")
    plt.ylabel("Ca2+-bound Troponin")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.plot(mu, aucs, marker="o", linewidth=1.2)
    plt.xlabel("MU index")
    plt.ylabel("AUC of Ca2+-bound Troponin")
    plt.title(title.replace("Peak and mean", "Area under curve"))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path.with_name(out_path.stem + "_auc.png"), dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Ca2+-bound Troponin concentration variation from a saved .npy list/array."
    )

    parser.add_argument(
        "--free-ca",
        required=True,
        type=Path,
        help="Path to freeCa_list .npy file.",
    )
    parser.add_argument(
        "--time",
        default=None,
        type=Path,
        help="Optional time vector .npy file. If omitted, the script tries to auto-detect it.",
    )
    parser.add_argument(
        "--dt",
        default=None,
        type=float,
        help="Optional time step if no time .npy file is available.",
    )
    parser.add_argument(
        "--outdir",
        default=Path("freeCa_plots"),
        type=Path,
        help="Output directory for figures and CSV.",
    )
    parser.add_argument(
        "--mu-indices",
        default=None,
        type=str,
        help='Zero-based MU indices for line plots, e.g. "0,1,2" or "0:20:2".',
    )
    parser.add_argument(
        "--max-mus",
        default=12,
        type=int,
        help="Number of MUs to plot by default if --mu-indices is not provided.",
    )
    parser.add_argument(
        "--heatmap-norm",
        default="per_mu_max",
        choices=["none", "global_max", "per_mu_max"],
        help="Normalization used for heatmap.",
    )
    parser.add_argument(
        "--ylabel",
        default="Ca2+-bound Troponin concentration",
        type=str,
        help="Y-axis label for line plots.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show figures interactively in addition to saving them.",
    )

    args = parser.parse_args()

    free_ca_path = args.free_ca.resolve()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    obj = load_npy(free_ca_path)
    traces = as_trace_list(obj)

    n_mu = len(traces)
    n_time_guess = min(len(x) for x in traces)

    time_path = args.time
    if time_path is None:
        time_path = find_default_time_file(free_ca_path)
    if time_path is not None:
        time_path = time_path.resolve()

    time = load_time_vector(time_path, n_time_guess, dt=args.dt)
    traces, time = crop_traces_to_common_length(traces, time)

    arr = stack_traces(traces)

    indices = select_mu_indices(n_mu, args.mu_indices, args.max_mus)

    print("=" * 70)
    print("Ca2+-bound Troponin visualization")
    print(f"Input Ca2+-bound Troponin file : {free_ca_path}")
    print(f"Time file         : {time_path if time_path is not None else 'None'}")
    print(f"Output directory  : {outdir}")
    print(f"Number of MUs     : {n_mu}")
    print(f"Common trace len  : {arr.shape[1]}")
    print(f"Time range        : {time[0]:.6g} to {time[-1]:.6g}")
    print(f"Global Ca range   : {np.nanmin(arr):.6g} to {np.nanmax(arr):.6g}")
    print(f"Selected MUs      : {[i + 1 for i in indices]}  (one-based labels)")
    print("=" * 70)

    base = free_ca_path.stem

    plot_selected_traces(
        traces=traces,
        time=time,
        indices=indices,
        out_path=outdir / f"{base}_selected_traces.png",
        title=f"Ca2+-bound Troponin variation: selected MUs\n{free_ca_path.name}",
        ylabel=args.ylabel,
        show=args.show,
    )

    plot_stacked_traces(
        traces=traces,
        time=time,
        indices=indices,
        out_path=outdir / f"{base}_stacked_traces.png",
        title=f"Ca2+-bound Troponin variation: stacked selected MUs\n{free_ca_path.name}",
        ylabel=args.ylabel,
        show=args.show,
    )

    plot_heatmap(
        traces=traces,
        time=time,
        out_path=outdir / f"{base}_heatmap.png",
        title=f"Ca2+-bound Troponin heatmap across all MUs\n{free_ca_path.name}",
        heatmap_norm=args.heatmap_norm,
        show=args.show,
    )

    plot_summary(
        traces=traces,
        time=time,
        out_path=outdir / f"{base}_peak_mean_summary.png",
        title=f"Peak and mean Ca2+-bound Troponin per MU\n{free_ca_path.name}",
        show=args.show,
    )

    csv_path = outdir / f"{base}_summary.csv"
    save_summary_csv(csv_path, traces, time)

    print("Saved:")
    print(f"  {outdir / f'{base}_selected_traces.png'}")
    print(f"  {outdir / f'{base}_stacked_traces.png'}")
    print(f"  {outdir / f'{base}_heatmap.png'}")
    print(f"  {outdir / f'{base}_peak_mean_summary.png'}")
    print(f"  {outdir / f'{base}_peak_mean_summary_auc.png'}")
    print(f"  {csv_path}")


if __name__ == "__main__":
    main()
