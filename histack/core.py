"""HiStack: Hierarchy-Annotated Stacking.

A hierarchical model (HE+ with LCPN or LCL local classifiers over a generated
class tree) annotates every instance with its 2k-2 node (branch) probabilities.
A meta-classifier is then trained on the annotations (stack 'A') or on the
annotations concatenated with the original features (stack 'AX').
"""
import copy
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .hierarchy import ccm_hac_linkage
from .hier_struct import hier_binary_tree

_HE = {"lcpn": "lcpn+", "lcl": "lcl+"}


def default_meta():
    """Scaled logistic regression, the meta-classifier of the paper's best F1 configuration."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))


class HiStackClassifier(ClassifierMixin, BaseEstimator):
    """Hierarchy-Annotated Stacking classifier.

    Parameters
    ----------
    base_estimator : classifier with ``predict_proba``
        Local classifier used at every node of the hierarchy (e.g. RandomForest, ExtraTrees, XGBoost).
    meta_estimator : classifier, default=None
        Classifier trained on the stack. ``None`` uses StandardScaler + LogisticRegression.
    he_type : {'lcpn', 'lcl'}, default='lcl'
        Local classifier per parent node, or local classifier per level.
    annotation : {'ins', 'oof', 'holdout'}, default='ins'
        How training instances are annotated.
        'ins'     : by the hierarchical model fitted on the full training set (in-sample);
        'oof'     : out-of-fold, by models fitted on the other ``n_splits - 1`` folds;
        'holdout' : a model fitted on ``1 - holdout_size`` of the data annotates the rest,
                    and only the annotated part trains the meta-classifier.
        Test instances are always annotated by the model fitted on the full training set,
        so test data never enter any fit.
    stack : {'A', 'AX', 'logA', 'logAX'}, default='AX'
        Meta-classifier input: annotations only, or annotations plus the original features.
        The 'log' variants use log(clip(annotations, log_eps, 1)); a linear meta-classifier on
        log annotations contains the HE+ decision rule as a special case (Proposition 1 of the paper).
    log_eps : float, default=1e-6
    n_splits : int, default=5
    holdout_size : float, default=0.25
    multi_process : bool, default=False
        Fit local classifiers of the hierarchy in parallel processes (joblib).
    random_state : int or None

    Attributes
    ----------
    classes_ : original class labels
    linkage_ : SciPy linkage matrix of the generated class hierarchy
    tree_ : fitted hierarchical model (``hier_struct.hier_binary_tree``)
    meta_ : fitted meta-classifier
    n_annotations_ : 2k - 2
    """

    def __init__(self, base_estimator=None, meta_estimator=None, he_type="lcl", annotation="ins",
                 stack="AX", log_eps=1e-6, n_splits=5, holdout_size=0.25, multi_process=False, random_state=None):
        self.base_estimator = base_estimator
        self.meta_estimator = meta_estimator
        self.he_type = he_type
        self.annotation = annotation
        self.stack = stack
        self.log_eps = log_eps
        self.n_splits = n_splits
        self.holdout_size = holdout_size
        self.multi_process = multi_process
        self.random_state = random_state

    # ------------------------------------------------------------------ helpers
    def _base(self):
        if self.base_estimator is None:
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(random_state=self.random_state)
        return clone(self.base_estimator)

    def _fit_tree(self, X, y):
        tree = hier_binary_tree(y_train=y, link_mat=self.linkage_)
        tree.fit(self._base(), X, he_type=_HE[self.he_type], multi_process=self.multi_process)
        return tree

    @staticmethod
    def _annotate(tree, X, he_type):
        tree.predict(X, he_type=_HE[he_type])
        return np.asarray(tree.pred_proba_all, dtype=float)

    def _stack(self, A, X):
        stack = self.stack
        if stack.startswith("log"):
            A = np.log(np.clip(A, self.log_eps, 1.0))
            stack = stack[3:]
        return A if stack == "A" else np.hstack([A, X])

    def _check_params(self):
        if self.he_type not in _HE:
            raise ValueError("he_type must be 'lcpn' or 'lcl'.")
        if self.annotation not in ("ins", "oof", "holdout"):
            raise ValueError("annotation must be 'ins', 'oof' or 'holdout'.")
        if self.stack not in ("A", "AX", "logA", "logAX"):
            raise ValueError("stack must be 'A', 'AX', 'logA' or 'logAX'.")

    # ------------------------------------------------------------------ API
    def fit(self, X, y):
        self._check_params()
        X = np.asarray(X, dtype=float)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_ = self._le.transform(y)
        if len(self.classes_) < 3:
            raise ValueError("HiStack needs at least 3 classes; use the base classifier directly for binary problems.")
        self.n_features_in_ = X.shape[1]
        self.linkage_ = ccm_hac_linkage(X, y_)
        self.n_annotations_ = 2 * len(self.classes_) - 2

        # hierarchical model on the full training set (annotates test data)
        self.tree_ = self._fit_tree(X, y_)

        if self.annotation == "ins":
            rows = np.arange(len(y_))
            A = self._annotate(self.tree_, X, self.he_type)
        elif self.annotation == "oof":
            A = np.zeros((len(y_), self.n_annotations_))
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            for tr, va in skf.split(X, y_):
                if len(np.unique(y_[tr])) < len(self.classes_):
                    raise ValueError("A fold misses a class; reduce n_splits.")
                A[va] = self._annotate(self._fit_tree(X[tr], y_[tr]), X[va], self.he_type)
            rows = np.arange(len(y_))
        else:  # holdout
            tr, va = train_test_split(np.arange(len(y_)), test_size=self.holdout_size,
                                      stratify=y_, random_state=self.random_state)
            A = self._annotate(self._fit_tree(X[tr], y_[tr]), X[va], self.he_type)
            rows = va

        meta = default_meta() if self.meta_estimator is None else clone(self.meta_estimator)
        self.meta_ = meta.fit(self._stack(A, X[rows]), y_[rows])
        return self

    def transform(self, X):
        """Hierarchy annotations phi(x) in [0, 1]^(2k-2) from the full-data hierarchical model."""
        check_is_fitted(self, "meta_")
        return self._annotate(self.tree_, np.asarray(X, dtype=float), self.he_type)

    annotate = transform

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        P = self.meta_.predict_proba(self._stack(self.transform(X), X))
        out = np.zeros((X.shape[0], len(self.classes_)))
        out[:, self.meta_.classes_] = P          # meta may have seen a subset of classes (holdout)
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def predict_he(self, X):
        """Prediction of the hierarchical model alone (HE+ decoding: product of path probabilities)."""
        check_is_fitted(self, "tree_")
        y = self.tree_.predict(np.asarray(X, dtype=float), he_type=_HE[self.he_type])
        return self.classes_[np.asarray(y, dtype=int)]
