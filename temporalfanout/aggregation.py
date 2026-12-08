from .feature_join import join_features
from .layers import apply_layer
from .readout import root_vectors

from .attention import (  # noqa: F401  re-exported trainable attention API
    AgeBinScheme,
    AgeBins,
    AttentionResult,
    AttentionTrainer,
    AttentionAggregator,
    AttentionModel,
    attention_group,
    attention_loss_and_gradients,
    attention_on_sample,
    zero_biases,
)


def embed(sampled, features, self_weight=0.5):
    if not 0 <= self_weight <= 1:
        raise ValueError('self weight must be between zero and one')
    values = join_features(sampled.contexts, features)
    for block in reversed(sampled.blocks):
        values = apply_layer(block, values, self_weight)
    return root_vectors(sampled.root_ids, values)


# Task-oriented aliases for the trainable attention aggregation.
attention_aggregate = attention_loss_and_gradients
train_attention = attention_group
AttentionLayer = AttentionTrainer
