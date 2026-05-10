"""HDORL: Hierarchical Dual-Observation Reinforcement Learning"""

# Lazy imports to avoid torch/CUDA initialization at import time
def get_extractors():
    """Import extractors on demand to avoid slow torch import."""
    from hdorl.models.feature_extractor import HDORLExtractor, DORLExtractor
    return HDORLExtractor, DORLExtractor

__version__ = "0.1.0"
__all__ = ["get_extractors"]
