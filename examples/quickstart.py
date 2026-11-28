"""HiStack quickstart on the 10-class digits data."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # run without installing

from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from histack import HiStackClassifier

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

# Configuration with the best macro F1 in the paper: LCL hierarchy of random forests,
# in-sample annotation, stack = [annotations, features], logistic-regression meta-classifier.
clf = HiStackClassifier(base_estimator=RandomForestClassifier(random_state=0),
                        he_type='lcl', annotation='ins', stack='AX', random_state=0)
clf.fit(X_tr, y_tr)

y_hs = clf.predict(X_te)
y_he = clf.predict_he(X_te)                 # the hierarchical model alone (HE+)
print(f'HiStack  macro F1 {f1_score(y_te, y_hs, average="macro"):.4f}  acc {accuracy_score(y_te, y_hs):.4f}')
print(f'LCL+[RF] macro F1 {f1_score(y_te, y_he, average="macro"):.4f}  acc {accuracy_score(y_te, y_he):.4f}')

A = clf.transform(X_te)                     # hierarchy annotations, shape (n, 2k - 2)
print('annotation matrix:', A.shape)
