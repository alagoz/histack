import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # run without installing

import numpy as np
import pytest
from sklearn.datasets import load_wine, make_classification
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from histack import HiStackClassifier, ccm_hac_linkage


def data():
    X, y = make_classification(n_samples=600, n_features=12, n_informative=8, n_classes=5,
                               n_clusters_per_class=1, random_state=0)
    return train_test_split(X, np.array(list("abcde"))[y], test_size=0.25, stratify=y, random_state=0)


def test_linkage_heights_increasing():
    X, y = load_wine(return_X_y=True)
    Z = ccm_hac_linkage(X, y)
    assert Z.shape == (2, 4) and np.all(np.diff(Z[:, 2]) > 0)


@pytest.mark.parametrize("he", ["lcpn", "lcl"])
@pytest.mark.parametrize("ann", ["ins", "oof", "holdout"])
@pytest.mark.parametrize("stack", ["A", "AX", "logA", "logAX"])
def test_fit_predict(he, ann, stack):
    Xtr, Xte, ytr, yte = data()
    clf = HiStackClassifier(RandomForestClassifier(n_estimators=30, random_state=0),
                            he_type=he, annotation=ann, stack=stack, random_state=0).fit(Xtr, ytr)
    A = clf.transform(Xte)
    assert A.shape == (len(Xte), 2 * 5 - 2) and A.min() >= 0 and A.max() <= 1
    P = clf.predict_proba(Xte)
    assert P.shape == (len(Xte), 5) and np.allclose(P.sum(1), 1)
    assert set(clf.predict(Xte)) <= set("abcde")
    assert clf.score(Xte, yte) > 0.5
    assert set(clf.predict_he(Xte)) <= set("abcde")


def test_binary_rejected():
    X, y = make_classification(n_samples=100, random_state=0)
    with pytest.raises(ValueError):
        HiStackClassifier(ExtraTreesClassifier(n_estimators=10)).fit(X, y)


def test_log_linear_decoder_reproduces_he_plus():
    """Proposition 1: argmax of W log(phi) equals the HE+ prediction."""
    Xtr, Xte, ytr, yte = data()
    for he in ["lcpn", "lcl"]:
        clf = HiStackClassifier(RandomForestClassifier(n_estimators=30, random_state=0),
                                he_type=he, random_state=0).fit(Xtr, ytr)
        A = clf.transform(Xte)
        tree = clf.tree_
        k = len(clf.classes_)
        W = np.zeros((k, A.shape[1]))
        for c, path in enumerate(tree.branches_for_leaves if hasattr(tree, "branches_for_leaves") else []):
            W[c, path] = 1
        if not W.any():
            pytest.skip("tree does not expose its root-to-leaf paths")
        dec = np.argmax(np.log(np.clip(A, 1e-12, 1)) @ W.T, axis=1)
        he_pred = clf._le.transform(clf.predict_he(Xte))
        assert np.mean(dec == he_pred) > 0.99
