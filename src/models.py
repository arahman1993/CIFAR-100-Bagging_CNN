"""CNN architectures for CIFAR-100 classification and bagging ensembles."""

from __future__ import annotations

from dataclasses import dataclass
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers

from .data import INPUT_SHAPE, NUM_CLASSES


@dataclass(frozen=True)
class CNNConfig:
    """Architecture specification for a configurable VGG-style CNN."""

    name: str
    block_filters: tuple[int, ...]
    dense_units: int = 256
    conv_dropout: float = 0.25
    dense_dropout: float = 0.4
    use_batch_norm: bool = True
    use_global_avg_pool: bool = True
    weight_decay: float = 1e-4


# Default strong base learner used for the Baseline CNN and Bagging CNN ensemble.
BASELINE_CONFIG = CNNConfig(
    name="baseline_cnn",
    block_filters=(64, 128, 256),
    dense_units=256,
    conv_dropout=0.25,
    dense_dropout=0.45,
    use_batch_norm=True,
    use_global_avg_pool=True,
    weight_decay=1e-4,
)

# Modernized versions of the 5 varied architectures from the original course notebook
# (3 deeper 2-block CNNs + 2 shallower 1-block CNNs), preserving Flatten() so their
# parameter counts stay comparable to the original course setup rather than shrinking
# drastically under GlobalAveragePooling2D.
HETEROGENEOUS_CONFIGS: tuple[CNNConfig, ...] = (
    CNNConfig(
        name="hetero_cnn_1",
        block_filters=(32, 64),
        dense_units=512,
        conv_dropout=0.25,
        dense_dropout=0.5,
        use_batch_norm=True,
        use_global_avg_pool=False,
    ),
    CNNConfig(
        name="hetero_cnn_2",
        block_filters=(16, 32),
        dense_units=256,
        conv_dropout=0.25,
        dense_dropout=0.5,
        use_batch_norm=True,
        use_global_avg_pool=False,
    ),
    CNNConfig(
        name="hetero_cnn_3",
        block_filters=(8, 16),
        dense_units=128,
        conv_dropout=0.25,
        dense_dropout=0.5,
        use_batch_norm=True,
        use_global_avg_pool=False,
    ),
    CNNConfig(
        name="hetero_cnn_4",
        block_filters=(32,),
        dense_units=512,
        conv_dropout=0.25,
        dense_dropout=0.5,
        use_batch_norm=True,
        use_global_avg_pool=False,
    ),
    CNNConfig(
        name="hetero_cnn_5",
        block_filters=(16,),
        dense_units=256,
        conv_dropout=0.25,
        dense_dropout=0.5,
        use_batch_norm=True,
        use_global_avg_pool=False,
    ),
)


def build_data_augmentation() -> tf.keras.Sequential:
    """Build on-the-fly data augmentation layers active only during training."""
    return models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
        ],
        name="data_augmentation",
    )


def build_cnn_from_config(
    config: CNNConfig,
    learning_rate: float = 1e-3,
    use_augmentation: bool = True,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> tf.keras.Model:
    """Build and compile a VGG-style CNN from a CNNConfig specification.

    Uses sparse categorical cross-entropy (integer labels) and reports both
    Top-1 accuracy and Top-5 accuracy.
    """
    reg = (
        regularizers.l2(config.weight_decay) if config.weight_decay > 0 else None
    )

    inputs = layers.Input(shape=input_shape)
    x = inputs
    if use_augmentation:
        x = build_data_augmentation()(x)

    for filters in config.block_filters:
        x = layers.Conv2D(
            filters,
            (3, 3),
            padding="same",
            use_bias=not config.use_batch_norm,
            kernel_regularizer=reg,
        )(x)
        if config.use_batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        x = layers.Conv2D(
            filters,
            (3, 3),
            padding="same",
            use_bias=not config.use_batch_norm,
            kernel_regularizer=reg,
        )(x)
        if config.use_batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        x = layers.MaxPooling2D(pool_size=(2, 2))(x)
        if config.conv_dropout > 0:
            x = layers.Dropout(config.conv_dropout)(x)

    if config.use_global_avg_pool:
        x = layers.GlobalAveragePooling2D()(x)
    else:
        x = layers.Flatten()(x)

    x = layers.Dense(
        config.dense_units,
        use_bias=not config.use_batch_norm,
        kernel_regularizer=reg,
    )(x)
    if config.use_batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if config.dense_dropout > 0:
        x = layers.Dropout(config.dense_dropout)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=config.name)
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(
                k=5, name="top5_accuracy"
            ),
        ],
    )
    return model


def build_baseline_cnn(
    name: str = "baseline_cnn",
    learning_rate: float = 1e-3,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """Convenience helper to build the default strong CNN base learner."""
    cfg = CNNConfig(
        name=name,
        block_filters=BASELINE_CONFIG.block_filters,
        dense_units=BASELINE_CONFIG.dense_units,
        conv_dropout=BASELINE_CONFIG.conv_dropout,
        dense_dropout=BASELINE_CONFIG.dense_dropout,
        use_batch_norm=BASELINE_CONFIG.use_batch_norm,
        use_global_avg_pool=BASELINE_CONFIG.use_global_avg_pool,
        weight_decay=BASELINE_CONFIG.weight_decay,
    )
    return build_cnn_from_config(
        cfg,
        learning_rate=learning_rate,
        use_augmentation=use_augmentation,
    )
