"""Hierarchy generation: CCM-HAC (class-conditional means + agglomerative clustering).

This is the hierarchy-generation setting used in the HiStack paper and in HiGEC
(Alagoz, JAIR 2026): each class is represented by the mean of its training
instances, classes are compared with the Euclidean distance, and the class tree
is built by complete-linkage agglomerative clustering. The full set of HiGEC
generators is available at https://github.com/alagoz/higec.
"""
import numpy as np
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import pdist


def ccm_hac_linkage(X, y, metric="euclidean", method="complete"):
    """Return a SciPy linkage matrix over the classes 0..k-1.

    Parameters
    ----------
    X : array of shape (m, n)
    y : integer labels in 0..k-1, every class present
    metric, method : passed to ``scipy.spatial.distance.pdist`` / ``scipy.cluster.hierarchy.linkage``

    Notes
    -----
    Only the merge order defines the tree. Merge heights are replaced by 1..k-1,
    which keeps them strictly increasing (needed when the tree is cut level by level).
    """
    X = np.asarray(X, dtype=float); y = np.asarray(y)
    k = int(y.max()) + 1
    if k < 3:
        raise ValueError("A class hierarchy needs at least 3 classes.")
    means = np.vstack([X[y == c].mean(axis=0) for c in range(k)])
    Z = sch.linkage(pdist(means, metric=metric), method=method)
    Z[:, 2] = np.arange(1, k, dtype=float)
    return Z
