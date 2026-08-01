import os

import numpy as np

os.environ.setdefault("KERAS_BACKEND", "jax")
import keras
from keras import layers, ops


class BrainSummaryNet(keras.Model):
    """Summary network for TRIBEv2 brain response sequences.

    Expected input is a dictionary with
        inputs["x"]    : brain responses, shape (B, T, 20484)
        inputs["mask"] : valid-frame mask, shape (B, T)

    Architecture fixed to the final single configuration:
        vertex standardization
        fixed PCA projection: 20484 -> 4096
        residual PCA MLP:     4096 -> 64
        residual frame MLP:     64 -> 128
        masked mean over time
        summary head:          128 -> 128

    The mask is created by the data loader during padding/truncation. It is used
    only in the final temporal mean because all preceding operations are applied
    frame-wise and therefore do not mix padded frames into valid frames.
    """

    def __init__(
        self,
        pca_basis: np.ndarray,
        vertex_mean: np.ndarray,
        vertex_std: np.ndarray,
        num_vertices: int = 20484,
        pca_dim: int = 4096,
        spectral_hidden: int = 64,
        frame_hidden: int = 128,
        summary_dim: int = 128,
        dropout_rate: float = 0.1,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()

        self.num_vertices = num_vertices
        self.pca_dim = pca_dim
        self.spectral_hidden = spectral_hidden
        self.frame_hidden = frame_hidden
        self.summary_dim = summary_dim
        self.dropout_rate = dropout_rate
        self.epsilon = epsilon

        pca_basis = np.asarray(pca_basis, dtype=np.float32)
        vertex_mean = np.asarray(vertex_mean, dtype=np.float32).reshape(-1)
        vertex_std = np.asarray(vertex_std, dtype=np.float32).reshape(-1)

        if pca_basis.shape != (self.num_vertices, self.pca_dim):
            raise ValueError(
                f"pca_basis must have shape ({self.num_vertices}, {self.pca_dim}), "
                f"got {pca_basis.shape}."
            )
        if vertex_mean.shape != (self.num_vertices,):
            raise ValueError(
                f"vertex_mean must have shape ({self.num_vertices},), got {vertex_mean.shape}."
            )
        if vertex_std.shape != (self.num_vertices,):
            raise ValueError(
                f"vertex_std must have shape ({self.num_vertices},), got {vertex_std.shape}."
            )

        vertex_std = np.maximum(vertex_std, self.epsilon)

        self.vertex_mean = self.add_weight(
            name="vertex_mean",
            shape=(self.num_vertices,),
            initializer=keras.initializers.Constant(vertex_mean),
            trainable=False,
        )
        self.vertex_std = self.add_weight(
            name="vertex_std",
            shape=(self.num_vertices,),
            initializer=keras.initializers.Constant(vertex_std),
            trainable=False,
        )
        self.pca_basis = self.add_weight(
            name="pca_basis",
            shape=(self.num_vertices, self.pca_dim),
            initializer=keras.initializers.Constant(pca_basis),
            trainable=False,
        )

        # Former spectral_mlp from the ablation code: 4096 -> 64.
        self.pca_norm = layers.LayerNormalization(epsilon=1e-5, name="pca_norm")
        self.pca_dense_1 = layers.Dense(self.spectral_hidden, activation="gelu", name="pca_dense_1")
        self.pca_dropout_1 = layers.Dropout(self.dropout_rate, name="pca_dropout_1")
        self.pca_dense_2 = layers.Dense(self.spectral_hidden, name="pca_dense_2")
        self.pca_dropout_2 = layers.Dropout(self.dropout_rate, name="pca_dropout_2")
        self.pca_skip = layers.Dense(self.spectral_hidden, use_bias=False, name="pca_skip")

        # Former fusion_mlp from the ablation code, now just the second frame-wise block: 64 -> 128.
        self.frame_norm = layers.LayerNormalization(epsilon=1e-5, name="frame_norm")
        self.frame_dense_1 = layers.Dense(self.frame_hidden, activation="gelu", name="frame_dense_1")
        self.frame_dropout_1 = layers.Dropout(self.dropout_rate, name="frame_dropout_1")
        self.frame_dense_2 = layers.Dense(self.frame_hidden, name="frame_dense_2")
        self.frame_dropout_2 = layers.Dropout(self.dropout_rate, name="frame_dropout_2")
        self.frame_skip = layers.Dense(self.frame_hidden, use_bias=False, name="frame_skip")

        self.summary_norm = layers.LayerNormalization(epsilon=1e-5, name="summary_norm")
        self.summary_dense_1 = layers.Dense(self.summary_dim, activation="gelu", name="summary_dense_1")
        self.summary_dropout = layers.Dropout(self.dropout_rate, name="summary_dropout")
        self.summary_dense_2 = layers.Dense(self.summary_dim, name="summary_dense_2")

    def call(self, inputs: dict[str, object], training: bool = False):
        x = ops.convert_to_tensor(inputs["x"])
        mask = ops.cast(inputs["mask"], x.dtype)
        mask = ops.expand_dims(mask, axis=-1)

        h = (x - ops.convert_to_tensor(self.vertex_mean)) / ops.convert_to_tensor(self.vertex_std)
        h = ops.matmul(h, ops.convert_to_tensor(self.pca_basis))

        residual = self.pca_skip(h)
        y = self.pca_norm(h)
        y = self.pca_dense_1(y)
        y = self.pca_dropout_1(y, training=training)
        y = self.pca_dense_2(y)
        y = self.pca_dropout_2(y, training=training)
        h = residual + y

        residual = self.frame_skip(h)
        y = self.frame_norm(h)
        y = self.frame_dense_1(y)
        y = self.frame_dropout_1(y, training=training)
        y = self.frame_dense_2(y)
        y = self.frame_dropout_2(y, training=training)
        h = residual + y

        pooled = ops.sum(h * mask, axis=1) / ops.maximum(ops.sum(mask, axis=1), self.epsilon)

        z = self.summary_norm(pooled)
        z = self.summary_dense_1(z)
        z = self.summary_dropout(z, training=training)
        z = self.summary_dense_2(z)
        return z
