"""Feature selection (Information Gain) and dimensionality reduction (PCA) modules."""

from nids.features.information_gain import (
    InformationGainSelector,
    conditional_entropy_bits,
    shannon_entropy_bits,
)
from nids.features.pca_reducer import PCAReducer

__all__ = [
    "InformationGainSelector",
    "PCAReducer",
    "conditional_entropy_bits",
    "shannon_entropy_bits",
]
