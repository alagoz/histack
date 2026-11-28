"""HiStack: Hierarchy-Annotated Stacking for multiclass classification."""
from .hierarchy import ccm_hac_linkage
from .core import HiStackClassifier

__all__ = ["HiStackClassifier", "ccm_hac_linkage"]
__version__ = "1.0.0"
