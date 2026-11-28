"""Classifiers of the paper (default hyperparameters; gradient boosting with 100 estimators)."""
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

clf_dict = {
    'rf': RandomForestClassifier(),
    'etc': ExtraTreesClassifier(),
    'lr': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
}
try:
    from xgboost import XGBClassifier
    clf_dict['xgb'] = XGBClassifier(n_estimators=100)
except ImportError:
    pass
try:
    from lightgbm import LGBMClassifier
    clf_dict['lgb'] = LGBMClassifier(n_estimators=100, verbose=-1)
except ImportError:
    pass
try:
    from catboost import CatBoostClassifier
    clf_dict['catb'] = CatBoostClassifier(n_estimators=100, verbose=0)
except ImportError:
    pass
