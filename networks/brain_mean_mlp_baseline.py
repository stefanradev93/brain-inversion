from __future__ import annotations

import argparse
import pickle
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import keras
from keras import layers, ops

N_VERTICES = 20484


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        try:
            return super().find_class(module, name)
        except Exception:
            placeholder_mod = sys.modules.setdefault(module, types.ModuleType(module))
            if not hasattr(placeholder_mod, name):
                setattr(placeholder_mod, name, type(name, (), {}))
            return getattr(placeholder_mod, name)


def safe_load_brain_pickle(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as f:
        obj = _SafeUnpickler(f).load()
    if not isinstance(obj, dict) or "responses" not in obj:
        raise ValueError(f"Expected a dict with 'responses' in {path}.")
    return obj


def normalize_map_signed_unit(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    denom = max(float(np.max(np.abs(x))), eps)
    return x / denom


def mean_over_time(
    responses: np.ndarray,
    mode: str = "plain_mean",
    normalize_to_unit: bool = True,
) -> np.ndarray:
    x = np.asarray(responses, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != N_VERTICES:
        raise ValueError(f"Expected responses with shape (T, {N_VERTICES}), got {x.shape}")

    frame_energy = np.linalg.norm(x, axis=1)
    order = np.argsort(frame_energy)

    if mode == "plain_mean":
        pooled = x.mean(axis=0)
    elif mode == "energy_weighted_mean":
        w = frame_energy.astype(np.float64)
        pooled = np.average(x, axis=0, weights=w if np.sum(w) > 0 else None)
    elif mode == "top_half_energy_mean":
        idx = order[len(order) // 2 :]
        pooled = x[idx].mean(axis=0)
    elif mode == "top_quarter_energy_mean":
        idx = order[max(0, int(np.floor(0.75 * len(order)))) :]
        pooled = x[idx].mean(axis=0)
    elif mode == "trimmed_mean":
        lo = int(np.floor(0.1 * len(x)))
        hi = int(np.ceil(0.9 * len(x)))
        idx = order[lo:hi]
        pooled = x[idx].mean(axis=0) if len(idx) else x.mean(axis=0)
    else:
        raise ValueError(f"Unknown pooling mode: {mode}")

    pooled = pooled.astype(np.float32)
    return normalize_map_signed_unit(pooled) if normalize_to_unit else pooled


@dataclass
class MeanMLPConfig:
    num_vertices: int = N_VERTICES
    hidden_dims: Sequence[int] = (512, 256)
    summary_dim: int = 128
    dropout_rate: float = 0.1
    use_bayesflow_mlp: bool = True


class MeanMLPSummaryNet(keras.Model):
    """Very light baseline: mean over time -> plain MLP -> z.

    This is deliberately geometry-light. It is useful as a quick check whether a
    simple time-averaged summary already carries enough information to correlate
    with the 6 target scores before going deeper on mesh-aware encoders.
    """

    def __init__(self, config: MeanMLPConfig, name: str = "mean_mlp_summary_net", **kwargs):
        super().__init__(name=name, **kwargs)
        self.config = config
        self.backbone = self._build_backbone()

    def _build_backbone(self):
        if self.config.use_bayesflow_mlp:
            try:
                from bayesflow.networks import MLP
                # BayesFlow's MLP is a configurable simple MLP with optional
                # residual connections and dropout; use it directly if present.
                return MLP(
                    width=list(self.config.hidden_dims),
                    dropout=self.config.dropout_rate,
                    residual=False,
                    activation="gelu",
                    output_dim=self.config.summary_dim,
                )
            except Exception:
                pass

        layers_list = [layers.LayerNormalization(epsilon=1e-5)]
        for h in self.config.hidden_dims:
            layers_list += [
                layers.Dense(int(h), activation="gelu"),
                layers.Dropout(self.config.dropout_rate),
            ]
        layers_list.append(layers.Dense(self.config.summary_dim))
        return keras.Sequential(layers_list, name="fallback_mlp")

    def call(self, x, training: bool = False):
        x = ops.convert_to_tensor(x)
        if len(x.shape) != 2 or int(x.shape[-1]) != self.config.num_vertices:
            raise ValueError(f"Expected x with shape (B, {self.config.num_vertices}), got {x.shape}")
        return self.backbone(x, training=training)


def load_brain_as_mean_batch(brain_pkl: str | Path, mode: str = "plain_mean") -> tuple[np.ndarray, dict[str, Any]]:
    obj = safe_load_brain_pickle(brain_pkl)
    pooled = mean_over_time(obj["responses"], mode=mode, normalize_to_unit=True)
    x = pooled[None, :].astype(np.float32)
    targets = {k: obj.get(k, None) for k in ["valence", "arousal", "dominance", "subjectivity", "certainty", "formality"]}
    return x, targets


def main():
    parser = argparse.ArgumentParser(description="Mean-over-time + MLP summary baseline for TRIBE brain pickles.")
    parser.add_argument("brain_pkl", type=str)
    parser.add_argument("--mode", type=str, default="plain_mean", choices=[
        "plain_mean", "energy_weighted_mean", "top_half_energy_mean", "top_quarter_energy_mean", "trimmed_mean"
    ])
    parser.add_argument("--summary-dim", type=int, default=128)
    args = parser.parse_args()

    x, targets = load_brain_as_mean_batch(args.brain_pkl, mode=args.mode)
    model = MeanMLPSummaryNet(MeanMLPConfig(summary_dim=args.summary_dim))
    z = model(x, training=False)

    print(f"Loaded: {args.brain_pkl}")
    print(f"Pooling mode: {args.mode}")
    print(f"Mean-pooled input shape: {x.shape}")
    print(f"Summary z shape: {tuple(ops.shape(z))}")
    print("z preview (first 8 values):")
    print(np.asarray(z)[0, :8])
    print("Targets:")
    print(targets)


if __name__ == "__main__":
    main()
