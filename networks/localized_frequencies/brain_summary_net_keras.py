
from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Any, Optional, Sequence

import numpy as np

# Prefer the user's configured Keras backend. If none is set, default to
# TensorFlow-like behavior outside this sandbox by leaving it untouched.
# In this sandbox, KERAS_BACKEND may be set by the caller before import.
os.environ["KERAS_BACKEND"] = "jax"
import keras
from keras import layers, ops


@dataclass
class SummaryNetConfig:
    """Configuration for the lightweight brain-to-score summary network.

    Designed for response tensors of shape (B, T, V) with:
      - B = batch size
      - T = variable number of 1-second segments
      - V = fixed number of cortical vertices, default 20484

    The model returns a fixed-dimensional summary vector z for downstream
    BayesFlow inference. It intentionally does not include a deterministic
    score head.
    """

    num_vertices: int = 20484
    spectral_hidden: int = 128
    patch_hidden: int = 128
    fused_hidden: int = 128
    temporal_hidden: int = 128
    summary_dim: int = 256
    temporal_kernel_sizes: Sequence[int] = (5, 3)
    dropout_rate: float = 0.1
    use_spectral_branch: bool = True
    use_patch_branch: bool = True
    use_attention_pooling: bool = True
    epsilon: float = 1e-6


class FixedVertexStandardization(layers.Layer):
    """Apply fixed vertex-wise standardization to x in (B, T, V)."""

    def __init__(
        self,
        vertex_mean: Optional[np.ndarray] = None,
        vertex_std: Optional[np.ndarray] = None,
        epsilon: float = 1e-6,
        name: str = "fixed_vertex_standardization",
        **kwargs,
    ) -> None:
        super().__init__(name=name, trainable=False, **kwargs)
        self.supports_masking = True
        self.epsilon = float(epsilon)

        if vertex_mean is None:
            vertex_mean = np.zeros((1,), dtype=np.float32)
        if vertex_std is None:
            vertex_std = np.ones((1,), dtype=np.float32)

        self._vertex_mean_np = np.asarray(vertex_mean, dtype=np.float32).reshape(-1)
        self._vertex_std_np = np.asarray(vertex_std, dtype=np.float32).reshape(-1)

    def build(self, input_shape) -> None:
        num_vertices = int(input_shape[-1])
        mean = self._vertex_mean_np
        std = self._vertex_std_np

        if mean.size == 1:
            mean = np.full((num_vertices,), float(mean[0]), dtype=np.float32)
        if std.size == 1:
            std = np.full((num_vertices,), float(std[0]), dtype=np.float32)

        if mean.shape != (num_vertices,):
            raise ValueError(
                f"vertex_mean must have shape ({num_vertices},), got {mean.shape}."
            )
        if std.shape != (num_vertices,):
            raise ValueError(
                f"vertex_std must have shape ({num_vertices},), got {std.shape}."
            )

        std = np.maximum(std, self.epsilon)

        self.vertex_mean = self.add_weight(
            name="vertex_mean",
            shape=(num_vertices,),
            initializer=keras.initializers.Constant(mean),
            trainable=False,
        )
        self.vertex_std = self.add_weight(
            name="vertex_std",
            shape=(num_vertices,),
            initializer=keras.initializers.Constant(std),
            trainable=False,
        )

    def call(self, x):
        return (x - self.vertex_mean) / self.vertex_std

    def compute_mask(self, inputs, mask=None):
        return mask


class FixedMatrixProjection(layers.Layer):
    """Apply a fixed linear projection along the last axis."""

    def __init__(
        self,
        matrix: np.ndarray,
        normalize_columns: bool = False,
        name: str = "fixed_matrix_projection",
        **kwargs,
    ) -> None:
        super().__init__(name=name, trainable=False, **kwargs)
        self.supports_masking = True
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"matrix must be rank-2, got shape {matrix.shape}.")
        if normalize_columns:
            denom = np.linalg.norm(matrix, axis=0, keepdims=True) + 1e-8
            matrix = matrix / denom
        self._matrix_np = matrix

    def build(self, input_shape) -> None:
        in_dim = int(input_shape[-1])
        if self._matrix_np.shape[0] != in_dim:
            raise ValueError(
                f"Projection matrix first dimension must match input dim {in_dim}, "
                f"got {self._matrix_np.shape}."
            )
        self.matrix = self.add_weight(
            name="matrix",
            shape=self._matrix_np.shape,
            initializer=keras.initializers.Constant(self._matrix_np),
            trainable=False,
        )

    def call(self, x):
        return ops.matmul(x, self.matrix)

    def compute_mask(self, inputs, mask=None):
        return mask


class ResidualMLP(layers.Layer):
    """A light residual MLP operating on the last feature axis."""

    def __init__(
        self,
        hidden_dim: int,
        output_dim: int,
        dropout_rate: float = 0.1,
        activation: str = "gelu",
        name: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.supports_masking = True
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.dropout_rate = float(dropout_rate)
        self.activation = activation

        self.norm = layers.LayerNormalization(epsilon=1e-5)
        self.dense_1 = layers.Dense(self.hidden_dim, activation=self.activation)
        self.dropout_1 = layers.Dropout(self.dropout_rate)
        self.dense_2 = layers.Dense(self.output_dim)
        self.dropout_2 = layers.Dropout(self.dropout_rate)
        self.skip_proj = None

    def build(self, input_shape) -> None:
        input_dim = int(input_shape[-1])
        if input_dim != self.output_dim:
            self.skip_proj = layers.Dense(self.output_dim, use_bias=False)

    def call(self, x, training: bool = False):
        residual = x if self.skip_proj is None else self.skip_proj(x)
        h = self.norm(x)
        h = self.dense_1(h)
        h = self.dropout_1(h, training=training)
        h = self.dense_2(h)
        h = self.dropout_2(h, training=training)
        return residual + h

    def compute_mask(self, inputs, mask=None):
        return mask


class MaskedConv1DBlock(layers.Layer):
    """Mask-aware temporal Conv1D block."""

    def __init__(
        self,
        filters: int,
        kernel_size: int,
        dropout_rate: float = 0.1,
        activation: str = "gelu",
        name: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.supports_masking = True
        self.filters = int(filters)
        self.kernel_size = int(kernel_size)
        self.dropout_rate = float(dropout_rate)
        self.activation = activation

        self.norm = layers.LayerNormalization(epsilon=1e-5)
        self.conv = layers.Conv1D(
            filters=self.filters,
            kernel_size=self.kernel_size,
            padding="same",
            activation=self.activation,
        )
        self.dropout = layers.Dropout(self.dropout_rate)
        self.proj = None

    def build(self, input_shape) -> None:
        input_dim = int(input_shape[-1])
        if input_dim != self.filters:
            self.proj = layers.Dense(self.filters, use_bias=False)

    def call(self, x, mask=None, training: bool = False):
        residual = x if self.proj is None else self.proj(x)
        if mask is not None:
            mask_expanded = ops.expand_dims(ops.cast(mask, x.dtype), axis=-1)
            x = x * mask_expanded
        else:
            mask_expanded = None

        h = self.norm(x)
        h = self.conv(h)
        h = self.dropout(h, training=training)

        if mask_expanded is not None:
            h = h * mask_expanded
            residual = residual * mask_expanded

        return residual + h

    def compute_mask(self, inputs, mask=None):
        return mask


class MaskedMeanPooling(layers.Layer):
    """Masked mean pooling over time."""

    def __init__(self, epsilon: float = 1e-6, name: str = "masked_mean_pooling", **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.supports_masking = True
        self.epsilon = float(epsilon)

    def call(self, x, mask=None):
        if mask is None:
            return ops.mean(x, axis=1)
        weights = ops.expand_dims(ops.cast(mask, x.dtype), axis=-1)
        summed = ops.sum(x * weights, axis=1)
        denom = ops.sum(weights, axis=1)
        return summed / ops.maximum(denom, self.epsilon)

    def compute_mask(self, inputs, mask=None):
        return None


class MaskedAttentionPooling(layers.Layer):
    """A light learned attention pooling over time."""

    def __init__(
        self,
        hidden_dim: int,
        dropout_rate: float = 0.1,
        name: str = "masked_attention_pooling",
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.supports_masking = True
        self.hidden_dim = int(hidden_dim)
        self.dropout_rate = float(dropout_rate)
        self.score_mlp = keras.Sequential(
            [
                layers.LayerNormalization(epsilon=1e-5),
                layers.Dense(self.hidden_dim, activation="tanh"),
                layers.Dropout(self.dropout_rate),
                layers.Dense(1),
            ],
            name=f"{name}_mlp",
        )

    def call(self, x, mask=None, training: bool = False):
        logits = self.score_mlp(x, training=training)  # (B, T, 1)
        logits = ops.squeeze(logits, axis=-1)

        if mask is not None:
            very_negative = ops.cast(-1e9, logits.dtype)
            mask_bool = ops.cast(mask, "bool")
            logits = ops.where(mask_bool, logits, very_negative)

        weights = ops.softmax(logits, axis=1)
        weights = ops.expand_dims(weights, axis=-1)
        return ops.sum(x * weights, axis=1)

    def compute_mask(self, inputs, mask=None):
        return None


class BrainSummaryNet(keras.Model):
    """Lightweight summary network for TRIBE brain response sequences.

    Inputs
    ------
    x : tensor
        Response tensor of shape (B, T, V), with V usually 20484.
    mask : tensor, optional
        Boolean or float tensor of shape (B, T), where 1 marks valid timesteps.

    Returns
    -------
    z : tensor
        Summary embedding of shape (B, summary_dim), ready for downstream
        BayesFlow inference.
    """

    def __init__(
        self,
        config: SummaryNetConfig,
        spectral_basis: Optional[np.ndarray] = None,
        patch_pooling_matrix: Optional[np.ndarray] = None,
        vertex_mean: Optional[np.ndarray] = None,
        vertex_std: Optional[np.ndarray] = None,
        name: str = "brain_summary_net",
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.config = config

        if not (config.use_spectral_branch or config.use_patch_branch):
            raise ValueError("At least one branch must be enabled.")
        if config.use_spectral_branch and spectral_basis is None:
            raise ValueError("spectral_basis is required when use_spectral_branch=True.")
        if config.use_patch_branch and patch_pooling_matrix is None:
            raise ValueError("patch_pooling_matrix is required when use_patch_branch=True.")

        self.vertex_standardization = FixedVertexStandardization(
            vertex_mean=vertex_mean,
            vertex_std=vertex_std,
            epsilon=config.epsilon,
        )

        self.spectral_projection = None
        self.spectral_mlp = None
        if config.use_spectral_branch:
            self.spectral_projection = FixedMatrixProjection(
                matrix=np.asarray(spectral_basis, dtype=np.float32),
                normalize_columns=False,
                name="spectral_projection",
            )
            self.spectral_mlp = ResidualMLP(
                hidden_dim=config.spectral_hidden,
                output_dim=config.spectral_hidden,
                dropout_rate=config.dropout_rate,
                name="spectral_branch_mlp",
            )

        self.patch_projection = None
        self.patch_mlp = None
        if config.use_patch_branch:
            self.patch_projection = FixedMatrixProjection(
                matrix=np.asarray(patch_pooling_matrix, dtype=np.float32),
                normalize_columns=False,
                name="patch_pooling_projection",
            )
            self.patch_mlp = ResidualMLP(
                hidden_dim=config.patch_hidden,
                output_dim=config.patch_hidden,
                dropout_rate=config.dropout_rate,
                name="patch_branch_mlp",
            )

        branch_dim = 0
        if config.use_spectral_branch:
            branch_dim += config.spectral_hidden
        if config.use_patch_branch:
            branch_dim += config.patch_hidden

        self.fusion_mlp = ResidualMLP(
            hidden_dim=max(config.fused_hidden, branch_dim),
            output_dim=config.fused_hidden,
            dropout_rate=config.dropout_rate,
            name="fusion_mlp",
        )

        self.temporal_blocks = [
            MaskedConv1DBlock(
                filters=config.temporal_hidden,
                kernel_size=int(kernel_size),
                dropout_rate=config.dropout_rate,
                name=f"temporal_conv_block_{i}",
            )
            for i, kernel_size in enumerate(config.temporal_kernel_sizes)
        ]

        self.mean_pool = MaskedMeanPooling(epsilon=config.epsilon)
        self.attn_pool = (
            MaskedAttentionPooling(
                hidden_dim=config.temporal_hidden,
                dropout_rate=config.dropout_rate,
            )
            if config.use_attention_pooling
            else None
        )

        pooled_dim = config.temporal_hidden
        if self.attn_pool is not None:
            pooled_dim += config.temporal_hidden

        self.summary_head = keras.Sequential(
            [
                layers.LayerNormalization(epsilon=1e-5),
                layers.Dense(config.summary_dim, activation="gelu"),
                layers.Dropout(config.dropout_rate),
                layers.Dense(config.summary_dim),
            ],
            name="summary_head",
        )
        self._pooled_dim = pooled_dim

    def call(self, inputs, training: bool = False, return_intermediates: bool = False):
        if isinstance(inputs, (tuple, list)):
            if len(inputs) != 2:
                raise ValueError("If inputs is a tuple/list, it must be (x, mask).")
            x, mask = inputs
        elif isinstance(inputs, dict):
            x = inputs["x"]
            mask = inputs.get("mask", None)
        else:
            x = inputs
            mask = None

        x = ops.convert_to_tensor(x)
        if len(x.shape) != 3:
            raise ValueError(f"Expected x with rank 3, got shape {x.shape}.")

        if mask is not None:
            mask = ops.cast(mask, x.dtype)
            x = x * ops.expand_dims(mask, axis=-1)

        x = self.vertex_standardization(x)

        branch_outputs = []
        intermediates = {"x_standardized": x}

        if self.spectral_projection is not None:
            x_spec = self.spectral_projection(x)
            x_spec = self.spectral_mlp(x_spec, training=training)
            if mask is not None:
                x_spec = x_spec * ops.expand_dims(mask, axis=-1)
            branch_outputs.append(x_spec)
            intermediates["x_spec"] = x_spec

        if self.patch_projection is not None:
            x_patch = self.patch_projection(x)
            x_patch = self.patch_mlp(x_patch, training=training)
            if mask is not None:
                x_patch = x_patch * ops.expand_dims(mask, axis=-1)
            branch_outputs.append(x_patch)
            intermediates["x_patch"] = x_patch

        h = branch_outputs[0] if len(branch_outputs) == 1 else ops.concatenate(branch_outputs, axis=-1)
        h = self.fusion_mlp(h, training=training)
        if mask is not None:
            h = h * ops.expand_dims(mask, axis=-1)

        for block in self.temporal_blocks:
            h = block(h, mask=mask, training=training)

        intermediates["h_temporal"] = h

        pooled = [self.mean_pool(h, mask=mask)]
        if self.attn_pool is not None:
            pooled.append(self.attn_pool(h, mask=mask, training=training))
        pooled = pooled[0] if len(pooled) == 1 else ops.concatenate(pooled, axis=-1)

        z = self.summary_head(pooled, training=training)
        intermediates["z"] = z

        if return_intermediates:
            return z, intermediates
        return z

    def get_config(self):
        return {"config": asdict(self.config), "pooled_dim": self._pooled_dim}


def build_brain_summary_model(
    spectral_basis: Optional[np.ndarray],
    patch_pooling_matrix: Optional[np.ndarray],
    vertex_mean: Optional[np.ndarray] = None,
    vertex_std: Optional[np.ndarray] = None,
    config: Optional[SummaryNetConfig] = None,
    name: str = "brain_summary_net",
) -> BrainSummaryNet:
    """Factory for the lightweight brain-to-score summary network."""
    config = config or SummaryNetConfig()
    return BrainSummaryNet(
        config=config,
        spectral_basis=spectral_basis,
        patch_pooling_matrix=patch_pooling_matrix,
        vertex_mean=vertex_mean,
        vertex_std=vertex_std,
        name=name,
    )


def make_patch_pooling_matrix_from_assignments(
    assignments: np.ndarray,
    num_patches: Optional[int] = None,
    normalize: bool = True,
    dtype=np.float32,
) -> np.ndarray:
    """Build a fixed vertex->patch pooling matrix from integer assignments."""
    assignments = np.asarray(assignments).reshape(-1)
    if assignments.ndim != 1:
        raise ValueError("assignments must be a 1D array.")
    if np.any(assignments < 0):
        raise ValueError("assignments must be non-negative integers.")

    v = assignments.shape[0]
    k = int(assignments.max()) + 1 if num_patches is None else int(num_patches)

    matrix = np.zeros((v, k), dtype=dtype)
    matrix[np.arange(v), assignments.astype(np.int64)] = 1.0

    if normalize:
        denom = matrix.sum(axis=0, keepdims=True)
        denom = np.maximum(denom, 1.0)
        matrix = matrix / denom

    return matrix.astype(dtype)


def make_uniform_mask(lengths: np.ndarray, max_len: Optional[int] = None) -> np.ndarray:
    """Create a boolean mask of shape (B, T) from per-sample lengths."""
    lengths = np.asarray(lengths).reshape(-1)
    if max_len is None:
        max_len = int(lengths.max())
    steps = np.arange(max_len)[None, :]
    return steps < lengths[:, None]


def build_functional_summary_model(
    spectral_basis: Optional[np.ndarray],
    patch_pooling_matrix: Optional[np.ndarray],
    vertex_mean: Optional[np.ndarray] = None,
    vertex_std: Optional[np.ndarray] = None,
    config: Optional[SummaryNetConfig] = None,
    name: str = "brain_summary_model",
) -> keras.Model:
    """Functional Keras wrapper with explicit x and mask inputs."""
    config = config or SummaryNetConfig()
    summary_net = build_brain_summary_model(
        spectral_basis=spectral_basis,
        patch_pooling_matrix=patch_pooling_matrix,
        vertex_mean=vertex_mean,
        vertex_std=vertex_std,
        config=config,
        name=f"{name}_summary_core",
    )
    x_in = keras.Input(shape=(None, config.num_vertices), name="x")
    mask_in = keras.Input(shape=(None,), name="mask")
    z = summary_net((x_in, mask_in))
    return keras.Model(inputs={"x": x_in, "mask": mask_in}, outputs=z, name=name)


class _SegmentStub:
    """Fallback placeholder for TRIBE/neuralset Segment objects in pickles."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __setstate__(self, state) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state


class _BrainPickleUnpickler(pickle.Unpickler):
    """Allow reading saved brain pickles without requiring neuralset imports."""

    def find_class(self, module: str, name: str):
        if module == "neuralset.segments" and name == "Segment":
            return _SegmentStub
        return super().find_class(module, name)


def load_brain_pickle(brain_pkl_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a saved brain pickle while tolerating missing segment classes."""
    brain_pkl_path = Path(brain_pkl_path)
    with brain_pkl_path.open("rb") as f:
        return _BrainPickleUnpickler(f).load()


def prepare_brain_pickle_inputs(
    brain_pkl_path: str | os.PathLike[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load a saved brain pickle and prepare `(x, mask, data)` for the summary net.

    Returns
    -------
    x : np.ndarray
        Response tensor with shape (1, T, V).
    mask : np.ndarray
        Float mask with shape (1, T).
    data : dict
        Full loaded pickle payload.
    """
    data = load_brain_pickle(brain_pkl_path)
    responses = np.asarray(data["responses"], dtype=np.float32)
    if responses.ndim != 2:
        raise ValueError(
            f"Expected `responses` with shape (T, V), got {responses.shape}."
        )
    x = responses[None, ...]
    mask = np.ones((1, responses.shape[0]), dtype=np.float32)
    return x, mask, data


def _make_demo_spectral_basis(
    num_vertices: int,
    spectral_dim: int,
    seed: int = 13,
) -> np.ndarray:
    """Build a deterministic demo-only basis when no cortical basis is provided.

    This is only for smoke testing the summary net from a saved brain pickle.
    Replace it with the real fixed fsaverage5 spectral basis for actual training.
    """
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((num_vertices, spectral_dim)).astype(np.float32)
    basis /= np.linalg.norm(basis, axis=0, keepdims=True) + 1e-8
    return basis


def _make_demo_patch_assignments(
    num_vertices: int,
    num_patches: int,
) -> np.ndarray:
    """Build deterministic demo-only patch assignments from vertex indices.

    This fallback is intentionally simple and should be replaced by real localized
    fsaverage5 patches or parcel assignments for actual experiments.
    """
    edges = np.linspace(0, num_vertices, num_patches + 1, dtype=int)
    assignments = np.empty((num_vertices,), dtype=np.int32)
    for patch_idx in range(num_patches):
        assignments[edges[patch_idx] : edges[patch_idx + 1]] = patch_idx
    return assignments


def _resolve_default_brain_pkl() -> Path:
    candidates = [
        Path("/mnt/data/weather_1_brain.pkl"),
        Path("weather_1_brain.pkl"),
        Path("data/dev_brain_tts_aligned/weather_1.pkl"),
        Path("data/dev_brain_tts_aligned/weather_1_brain.pkl"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find a default example brain pickle. Pass --brain-pkl explicitly."
    )


def demo_summary_vector_from_brain_pickle(
    brain_pkl_path: str | os.PathLike[str],
    spectral_basis: Optional[np.ndarray] = None,
    patch_pooling_matrix: Optional[np.ndarray] = None,
    vertex_mean: Optional[np.ndarray] = None,
    vertex_std: Optional[np.ndarray] = None,
    config: Optional[SummaryNetConfig] = None,
    return_intermediates: bool = False,
):
    """Run the summary net on one saved brain pickle and return the summary vector."""
    x, mask, data = prepare_brain_pickle_inputs(brain_pkl_path)
    num_vertices = int(x.shape[-1])

    config = config or SummaryNetConfig(num_vertices=num_vertices)
    if spectral_basis is None and config.use_spectral_branch:
        spectral_basis = _make_demo_spectral_basis(num_vertices, config.spectral_hidden)
    if patch_pooling_matrix is None and config.use_patch_branch:
        assignments = _make_demo_patch_assignments(num_vertices, num_patches=192)
        patch_pooling_matrix = make_patch_pooling_matrix_from_assignments(assignments, normalize=True)

    model = build_brain_summary_model(
        spectral_basis=spectral_basis,
        patch_pooling_matrix=patch_pooling_matrix,
        vertex_mean=vertex_mean,
        vertex_std=vertex_std,
        config=config,
    )

    outputs = model((x, mask), training=False, return_intermediates=return_intermediates)
    return outputs, {"x": x, "mask": mask, "data": data, "model": model}



def example_usage() -> dict[str, tuple[int, ...]]:
    """Smoke-test style example with random dummy tensors."""
    batch_size = 2
    time_steps = 37
    num_vertices = 20484
    k = 128
    num_patches = 192

    spectral_basis = np.random.randn(num_vertices, k).astype(np.float32) / np.sqrt(num_vertices)
    patch_assignments = np.random.randint(0, num_patches, size=(num_vertices,))
    patch_matrix = make_patch_pooling_matrix_from_assignments(patch_assignments, num_patches)

    model = build_brain_summary_model(
        spectral_basis=spectral_basis,
        patch_pooling_matrix=patch_matrix,
        config=SummaryNetConfig(
            num_vertices=num_vertices,
            spectral_hidden=64,
            patch_hidden=64,
            fused_hidden=128,
            temporal_hidden=128,
            summary_dim=192,
        ),
    )

    x = np.random.randn(batch_size, time_steps, num_vertices).astype(np.float32)
    mask = np.array([[1] * time_steps, [1] * 31 + [0] * (time_steps - 31)], dtype=np.float32)

    z, intermediates = model((x, mask), training=False, return_intermediates=True)

    return {
        "x": tuple(x.shape),
        "mask": tuple(mask.shape),
        "x_spec": tuple(ops.shape(intermediates["x_spec"])),
        "x_patch": tuple(ops.shape(intermediates["x_patch"])),
        "h_temporal": tuple(ops.shape(intermediates["h_temporal"])),
        "z": tuple(ops.shape(z)),
    }


__all__ = [
    "SummaryNetConfig",
    "FixedVertexStandardization",
    "FixedMatrixProjection",
    "ResidualMLP",
    "MaskedConv1DBlock",
    "MaskedMeanPooling",
    "MaskedAttentionPooling",
    "BrainSummaryNet",
    "build_brain_summary_model",
    "build_functional_summary_model",
    "load_brain_pickle",
    "prepare_brain_pickle_inputs",
    "demo_summary_vector_from_brain_pickle",
    "make_patch_pooling_matrix_from_assignments",
    "make_uniform_mask",
    "example_usage",
]



def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the lightweight summary net on one saved brain pickle."
    )
    parser.add_argument(
        "--brain-pkl",
        type=str,
        default="/home/nbracher/Documents/Projects/brain-inversion/data/dev_brain_tts_aligned/business_1.pkl",
        help="Path to a saved TRIBE brain pickle. If omitted, a known example is used.",
    )
    parser.add_argument(
        "--spectral-basis",
        type=str,
        default=None,
        help="Optional .npy file with shape (V, k). If omitted, a demo basis is used.",
    )
    parser.add_argument(
        "--patch-pooling-matrix",
        type=str,
        default=None,
        help="Optional .npy file with shape (V, K). If omitted, demo patches are used.",
    )
    parser.add_argument("--summary-dim", type=int, default=192)
    parser.add_argument("--spectral-hidden", type=int, default=64)
    parser.add_argument("--patch-hidden", type=int, default=64)
    parser.add_argument("--fused-hidden", type=int, default=128)
    parser.add_argument("--temporal-hidden", type=int, default=128)
    parser.add_argument("--save-z", type=str, default=None, help="Optional .npy path to save the summary vector.")
    args = parser.parse_args()

    brain_pkl_path = Path(args.brain_pkl) if args.brain_pkl is not None else _resolve_default_brain_pkl()

    spectral_basis = np.load(args.spectral_basis).astype(np.float32) if args.spectral_basis else None
    patch_pooling_matrix = (
        np.load(args.patch_pooling_matrix).astype(np.float32)
        if args.patch_pooling_matrix
        else None
    )

    config = SummaryNetConfig(
        num_vertices=20484,
        spectral_hidden=args.spectral_hidden,
        patch_hidden=args.patch_hidden,
        fused_hidden=args.fused_hidden,
        temporal_hidden=args.temporal_hidden,
        summary_dim=args.summary_dim,
    )

    (z, intermediates), bundle = demo_summary_vector_from_brain_pickle(
        brain_pkl_path=brain_pkl_path,
        spectral_basis=spectral_basis,
        patch_pooling_matrix=patch_pooling_matrix,
        config=config,
        return_intermediates=True,
    )

    z_np = np.asarray(z)
    x = bundle["x"]
    mask = bundle["mask"]

    print(f"Loaded brain pickle: {brain_pkl_path}")
    print(f"Input x shape: {tuple(x.shape)}")
    print(f"Mask shape: {tuple(mask.shape)}")
    if "responses" in bundle["data"]:
        print(f"Responses shape in pickle: {tuple(bundle['data']['responses'].shape)}")
    print(f"Summary vector z shape: {tuple(z_np.shape)}")
    print("z preview (first 8 values):")
    print(np.round(z_np[0, :8], 6))

    if args.save_z:
        save_path = Path(args.save_z)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_path, z_np)
        print(f"Saved summary vector to: {save_path}")


if __name__ == "__main__":
    _main()
