"""substrate — base LLM + training stack for the idea-layer project.

The dense backbone lives here. The idea cluster is NOT in this package:
it plugs into the FFN extension point (see IDEA_CLUSTER.md).
"""
__version__ = "0.1.3"

from .config import SubstrateConfig, ModelConfig, TrainConfig
