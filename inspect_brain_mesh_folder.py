from __future__ import annotations

import argparse
import pickle
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tqdm import tqdm

N_VERTICES = 20484
N_HEMI_VERTICES = 10242


class _SafeUnpickler(pickle.Unpickler):
    """Fallback unpickler for TRIBE brain pickles containing segment objects."""

    def find_class(self, module: str, name: str):
        try:
            return super().find_class(module, name)
        except Exception:
            placeholder_mod = sys.modules.setdefault(module, types.ModuleType(module))
            if not hasattr(placeholder_mod, name):
                setattr(placeholder_mod, name, type(name, (), {}))
            return getattr(placeholder_mod, name)


@dataclass
class MeanVariants:
    plain_mean: np.ndarray
    energy_weighted_mean: np.ndarray
    top_half_energy_mean: np.ndarray
    top_quarter_energy_mean: np.ndarray
    trimmed_mean: np.ndarray


@dataclass
class FolderInspectionResult:
    sample_table: pd.DataFrame
    dataset_mean_of_sample_means: np.ndarray
    dataset_mean_of_sample_stds: np.ndarray
    dataset_mean_zero_frequency: np.ndarray
    dataset_mean_abs_of_sample_means: np.ndarray
    selected_example_maps: dict[str, np.ndarray]
    selected_example_name: str | None


def safe_load_brain_pickle(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("rb") as f:
        obj = _SafeUnpickler(f).load()
    if not isinstance(obj, dict) or "responses" not in obj:
        raise ValueError(f"Expected a dict with 'responses' in {path}.")
    return obj


def iter_brain_pickles(folder: str | Path, pattern: str = "*.pkl") -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    files = sorted(p for p in folder.glob(pattern) if p.is_file())
    if not files:
        raise FileNotFoundError(f"No brain pickles found in {folder} with pattern {pattern}")
    return files


def _as_2d_responses(responses: np.ndarray) -> np.ndarray:
    x = np.asarray(responses, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected responses with shape (T, V), got {x.shape}")
    if x.shape[1] != N_VERTICES:
        raise ValueError(f"Expected V={N_VERTICES}, got {x.shape[1]}")
    return x


def _normalize_signed_unit(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    denom = max(float(np.max(np.abs(x))), eps)
    return x / denom


def compute_mean_variants(x: np.ndarray) -> MeanVariants:
    x = _as_2d_responses(x)
    frame_energy = np.linalg.norm(x, axis=1)

    plain_mean = x.mean(axis=0)

    w = frame_energy.astype(np.float64)
    if np.sum(w) <= 0:
        energy_weighted_mean = plain_mean.copy()
    else:
        energy_weighted_mean = np.average(x, axis=0, weights=w)

    order = np.argsort(frame_energy)
    top_half_idx = order[len(order) // 2 :]
    top_quarter_idx = order[max(0, int(np.floor(0.75 * len(order)))) :]

    top_half_energy_mean = x[top_half_idx].mean(axis=0) if len(top_half_idx) else plain_mean.copy()
    top_quarter_energy_mean = x[top_quarter_idx].mean(axis=0) if len(top_quarter_idx) else plain_mean.copy()

    if len(x) >= 5:
        lo = int(np.floor(0.1 * len(x)))
        hi = int(np.ceil(0.9 * len(x)))
        trimmed_idx = order[lo:hi]
        trimmed_mean = x[trimmed_idx].mean(axis=0) if len(trimmed_idx) else plain_mean.copy()
    else:
        trimmed_mean = plain_mean.copy()

    return MeanVariants(
        plain_mean=plain_mean.astype(np.float32),
        energy_weighted_mean=energy_weighted_mean.astype(np.float32),
        top_half_energy_mean=top_half_energy_mean.astype(np.float32),
        top_quarter_energy_mean=top_quarter_energy_mean.astype(np.float32),
        trimmed_mean=trimmed_mean.astype(np.float32),
    )


def compute_sample_statistics(x: np.ndarray, name: str) -> tuple[dict[str, Any], MeanVariants]:
    x = _as_2d_responses(x)
    T = int(x.shape[0])
    frame_energy = np.linalg.norm(x, axis=1)
    frame_mean_abs = np.mean(np.abs(x), axis=1)
    frame_std = np.std(x, axis=1)
    frame_zero_frac = np.mean(np.isclose(x, 0.0), axis=1)

    sample_mean_map = x.mean(axis=0)
    sample_std_map = x.std(axis=0)
    vertex_zero_freq = np.mean(np.isclose(x, 0.0), axis=0)

    mean_variants = compute_mean_variants(x)

    row = {
        "sample": name,
        "T": T,
        "global_mean": float(np.mean(x)),
        "global_std": float(np.std(x)),
        "global_mean_abs": float(np.mean(np.abs(x))),
        "global_max_abs": float(np.max(np.abs(x))),
        "frame_energy_mean": float(np.mean(frame_energy)),
        "frame_energy_std": float(np.std(frame_energy)),
        "frame_mean_abs_mean": float(np.mean(frame_mean_abs)),
        "frame_std_mean": float(np.mean(frame_std)),
        "frame_zero_frac_mean": float(np.mean(frame_zero_frac)),
        "frame_zero_frac_max": float(np.max(frame_zero_frac)),
        "vertex_zero_freq_mean": float(np.mean(vertex_zero_freq)),
        "vertex_zero_freq_max": float(np.max(vertex_zero_freq)),
        "sample_mean_map_std": float(np.std(sample_mean_map)),
        "sample_std_map_mean": float(np.mean(sample_std_map)),
        "plain_vs_weighted_corr": _safe_corr(mean_variants.plain_mean, mean_variants.energy_weighted_mean),
        "plain_vs_tophalf_corr": _safe_corr(mean_variants.plain_mean, mean_variants.top_half_energy_mean),
        "plain_vs_topquarter_corr": _safe_corr(mean_variants.plain_mean, mean_variants.top_quarter_energy_mean),
    }
    return row, mean_variants


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def inspect_brain_folder(folder: str | Path, max_files: int | None = None) -> FolderInspectionResult:
    files = iter_brain_pickles(folder)
    if max_files is not None:
        files = files[: int(max_files)]

    rows: list[dict[str, Any]] = []
    sample_mean_maps = []
    sample_std_maps = []
    vertex_zero_freqs = []
    sample_mean_abs_maps = []
    example_candidate = None
    example_variants: MeanVariants | None = None

    for path in tqdm(files, desc="inspecting brain folder"):
        obj = safe_load_brain_pickle(path)
        x = _as_2d_responses(obj["responses"])
        row, variants = compute_sample_statistics(x, path.stem)
        rows.append(row)
        sample_mean_maps.append(x.mean(axis=0).astype(np.float32))
        sample_std_maps.append(x.std(axis=0).astype(np.float32))
        vertex_zero_freqs.append(np.mean(np.isclose(x, 0.0), axis=0).astype(np.float32))
        sample_mean_abs_maps.append(np.mean(np.abs(x), axis=0).astype(np.float32))

        score = row["frame_energy_mean"] * (1.0 - row["frame_zero_frac_mean"])
        if example_candidate is None or score > example_candidate[0]:
            example_candidate = (score, path.stem, x)
            example_variants = variants

    sample_table = pd.DataFrame(rows).sort_values("sample").reset_index(drop=True)
    dataset_mean_of_sample_means = np.mean(np.stack(sample_mean_maps, axis=0), axis=0)
    dataset_mean_of_sample_stds = np.mean(np.stack(sample_std_maps, axis=0), axis=0)
    dataset_mean_zero_frequency = np.mean(np.stack(vertex_zero_freqs, axis=0), axis=0)
    dataset_mean_abs_of_sample_means = np.mean(np.stack(sample_mean_abs_maps, axis=0), axis=0)

    selected_example_maps: dict[str, np.ndarray] = {}
    selected_example_name = None
    if example_candidate is not None and example_variants is not None:
        _, selected_example_name, x = example_candidate
        frame_energy = np.linalg.norm(x, axis=1)
        selected_example_maps = {
            "frame_low_energy": x[int(np.argmin(frame_energy))],
            "frame_mid_energy": x[int(np.argsort(frame_energy)[len(frame_energy) // 2])],
            "frame_high_energy": x[int(np.argmax(frame_energy))],
            "plain_mean": example_variants.plain_mean,
            "energy_weighted_mean": example_variants.energy_weighted_mean,
            "top_half_energy_mean": example_variants.top_half_energy_mean,
            "top_quarter_energy_mean": example_variants.top_quarter_energy_mean,
            "trimmed_mean": example_variants.trimmed_mean,
            "std_map": x.std(axis=0),
            "zero_frequency": np.mean(np.isclose(x, 0.0), axis=0),
        }

    return FolderInspectionResult(
        sample_table=sample_table,
        dataset_mean_of_sample_means=dataset_mean_of_sample_means.astype(np.float32),
        dataset_mean_of_sample_stds=dataset_mean_of_sample_stds.astype(np.float32),
        dataset_mean_zero_frequency=dataset_mean_zero_frequency.astype(np.float32),
        dataset_mean_abs_of_sample_means=dataset_mean_abs_of_sample_means.astype(np.float32),
        selected_example_maps={k: np.asarray(v, dtype=np.float32) for k, v in selected_example_maps.items()},
        selected_example_name=selected_example_name,
    )


def _plot_split_hemi_map(ax: plt.Axes, vec: np.ndarray, title: str, cmap: str = "coolwarm", vmin=None, vmax=None):
    vec = np.asarray(vec, dtype=np.float32).reshape(2, N_HEMI_VERTICES)
    im = ax.imshow(vec, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["LH", "RH"])
    ax.set_xlabel("Vertex index")
    return im


def save_quick_plots(result: FolderInspectionResult, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result.sample_table.to_csv(out_dir / "sample_stats.csv", index=False)

    # Global scalar diagnostics
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    result.sample_table["T"].hist(ax=axes[0, 0], bins=20)
    axes[0, 0].set_title("Distribution of T")

    result.sample_table["frame_energy_mean"].hist(ax=axes[0, 1], bins=30)
    axes[0, 1].set_title("Mean frame energy per sample")

    axes[1, 0].scatter(result.sample_table["frame_zero_frac_mean"], result.sample_table["frame_energy_mean"], s=12)
    axes[1, 0].set_xlabel("Mean zero fraction per frame")
    axes[1, 0].set_ylabel("Mean frame energy")
    axes[1, 0].set_title("Zero fraction vs frame energy")

    axes[1, 1].scatter(result.sample_table["global_mean_abs"], result.sample_table["sample_std_map_mean"], s=12)
    axes[1, 1].set_xlabel("Global mean abs")
    axes[1, 1].set_ylabel("Mean vertex std over time")
    axes[1, 1].set_title("Amplitude vs temporal variability")
    fig.savefig(out_dir / "folder_scalar_diagnostics.png", dpi=180)
    plt.close(fig)

    # Dataset-level maps as simple LH/RH heatmaps
    fig, axes = plt.subplots(2, 2, figsize=(16, 6), constrained_layout=True)
    im0 = _plot_split_hemi_map(axes[0, 0], result.dataset_mean_of_sample_means, "Dataset mean of sample means", cmap="coolwarm")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)
    im1 = _plot_split_hemi_map(axes[0, 1], result.dataset_mean_of_sample_stds, "Dataset mean of sample std maps", cmap="viridis")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)
    im2 = _plot_split_hemi_map(axes[1, 0], result.dataset_mean_zero_frequency, "Dataset mean zero frequency", cmap="magma", vmin=0.0, vmax=1.0)
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046)
    im3 = _plot_split_hemi_map(axes[1, 1], result.dataset_mean_abs_of_sample_means, "Dataset mean abs(sample mean map)", cmap="viridis")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.046)
    fig.savefig(out_dir / "dataset_map_heatmaps.png", dpi=180)
    plt.close(fig)

    # Example sample mean-function comparison
    if result.selected_example_maps:
        fig, axes = plt.subplots(3, 3, figsize=(18, 8), constrained_layout=True)
        items = list(result.selected_example_maps.items())
        for ax, (name, vec) in zip(axes.flat, items):
            cmap = "magma" if "zero" in name else ("viridis" if "std" in name else "coolwarm")
            vmin = 0.0 if "zero" in name else None
            vmax = 1.0 if "zero" in name else None
            im = _plot_split_hemi_map(ax, vec, f"{result.selected_example_name}: {name}", cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=ax, fraction=0.046)
        for ax in axes.flat[len(items):]:
            ax.axis("off")
        fig.savefig(out_dir / "selected_example_mean_function_comparison.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Quick folder-level inspection for TRIBE brain pickles.")
    parser.add_argument("folder", type=str, default="data/train_brain_tts_aligned", help="Folder containing brain *.pkl files, e.g. data/dev_brain_tts_aligned")
    parser.add_argument("--out-dir", type=str, default="inspect_brains", help="Directory for plots/csv. Default: <folder>/quick_inspection")
    parser.add_argument("--max-files", type=int, default=10000, help="Limit number of pickles for a dry run")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.folder) / "quick_inspection"
    result = inspect_brain_folder(args.folder, max_files=args.max_files)
    save_quick_plots(result, out_dir)

    print(f"Scanned {len(result.sample_table)} brain pickles from: {args.folder}")
    print(f"Saved outputs to: {out_dir}")
    print("\nTop-level quick stats:")
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(result.sample_table.describe(include="all").transpose()[["mean", "std", "min", "max"]].round(4))
    if result.selected_example_name is not None:
        print(f"\nSelected example for mean-function comparison: {result.selected_example_name}")


if __name__ == "__main__":
    main()
