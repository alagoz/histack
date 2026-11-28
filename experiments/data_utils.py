"""Dataset loading and scoring for the experiments.

The paper used ``loadOpenMLdata`` and ``get_score`` from the HiGEC repository
(https://github.com/alagoz/higec, utils.py). If that repository is on the path
(set the environment variable HIGEC_PATH to its folder), those functions are used,
which reproduces the paper's preprocessing exactly. Otherwise an equivalent
implementation based on scikit-learn's OpenML loader is used.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

_HIGEC = os.environ.get('HIGEC_PATH')
if _HIGEC:
    sys.path.insert(0, _HIGEC)
    from utils import loadOpenMLdata as load_openml_dataset, get_score  # noqa: F401
else:
    def load_openml_dataset(dset_id, clean_nan=True, nan_percent_thres=10, min_class_size=5, verbose=0):
        """Return ((X_num, X_cat), y) with categorical features as integer codes and y in 0..k-1."""
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(data_id=int(dset_id), as_frame=True, parser='auto')
        X, y = bunch.data.copy(), bunch.target
        counts = y.value_counts()
        keep = y.isin(counts[counts >= min_class_size].index)
        X, y = X[keep], y[keep]
        if clean_nan:
            nan_pct = 100 * X.isna().sum() / len(X)
            X = X.loc[:, nan_pct <= nan_percent_thres]
            ok = ~X.isna().any(axis=1)
            X, y = X[ok], y[ok]
        cat = [c for c in X.columns if str(X[c].dtype) in ('category', 'object', 'bool')]
        num = [c for c in X.columns if c not in cat]
        X_cat = np.column_stack([pd.Categorical(X[c]).codes for c in cat]) if cat else np.empty((len(X), 0))
        X_num = X[num].to_numpy(dtype=float) if num else np.empty((len(X), 0))
        y_ = LabelEncoder().fit_transform(np.asarray(y))
        if verbose:
            print(f'did {dset_id}: {len(y_)} rows, {len(num)} numeric + {len(cat)} categorical, {y_.max() + 1} classes')
        return (X_num, X_cat), pd.Series(y_, name='class')

    def get_score(y_true, y_pred=None, pred_proba=None, eval_metric='f1'):
        if eval_metric == 'f1':
            return f1_score(y_true, y_pred, average='macro')
        if eval_metric == 'acc':
            return accuracy_score(y_true, y_pred)
        if eval_metric == 'auc':
            if pred_proba.shape[1] > 2:
                return roc_auc_score(y_true, pred_proba, average='weighted', multi_class='ovr')
            return roc_auc_score(y_true, pred_proba[:, 1])
        raise ValueError(eval_metric)
