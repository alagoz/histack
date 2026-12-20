# HiStack: Hierarchy-Annotated Stacking

HiStack turns a hierarchical classifier into a feature generator for stacking.

1. **Hierarchy generation.** A binary class tree is built from the training data (CCM-HAC: class-conditional means, Euclidean distance, complete-linkage agglomerative clustering).
2. **Hierarchical model.** Local classifiers are fitted over the tree, one per parent node (LCPN) or one per level (LCL), as in the HE+ schemes of [HiGEC](https://github.com/alagoz/higec).
3. **Annotation.** Every instance is annotated with the probabilities of all 2k−2 branches of the tree: φ(x) ∈ [0, 1]^(2k−2).
4. **Meta-classification.** A meta-classifier learns to decode the annotations, alone (stack `A`) or together with the original features (stack `AX`), instead of the fixed path-product rule of HE+. The HE+ rule is itself a linear decoder of the log annotations, with the 0/1 path incidence matrix as weights and zero biases, so a linear meta-classifier on log annotations (`stack='logA'`) contains HE+ as a special case; `tests/test_histack.py` checks this numerically.

Training instances can be annotated in-sample (`ins`), out-of-fold (`oof`) or on a holdout part (`holdout`). Test instances are always annotated by the hierarchical model fitted on the full training set, so test data never enter any fit.

This repository contains the `histack` Python package, the experiment runner, all result files and the analysis script of the paper:

> C. Alagöz, *HiStack: Hierarchy-Annotated Stacking for Multi-Class Classification on Tabular Data*, submitted to Knowledge-Based Systems, 2026.

## Installation

```bash
git clone https://github.com/alagoz/histack.git
cd histack
pip install -e .                 # package only (numpy, scipy, scikit-learn, joblib)
pip install -r requirements.txt  # + everything for the experiments and analysis
```

## Usage

`HiStackClassifier` follows the scikit-learn estimator API.

```python
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from histack import HiStackClassifier

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

clf = HiStackClassifier(base_estimator=RandomForestClassifier(random_state=0),
                        he_type='lcl', annotation='ins', stack='AX', random_state=0)
clf.fit(X_tr, y_tr)
clf.predict(X_te)          # HiStack prediction
clf.predict_proba(X_te)
clf.predict_he(X_te)       # hierarchical model alone (HE+)
clf.transform(X_te)        # annotations, shape (n_samples, 2k - 2)
```

See `examples/quickstart.py`.

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `base_estimator` | classifier with `predict_proba` | `RandomForestClassifier` | local classifier at every node of the hierarchy |
| `meta_estimator` | classifier | `StandardScaler` + `LogisticRegression(C=1, max_iter=2000)` | decoder trained on the stack |
| `he_type` | `'lcpn'`, `'lcl'` | `'lcl'` | local classifier per parent node or per level |
| `annotation` | `'ins'`, `'oof'`, `'holdout'` | `'ins'` | how training instances are annotated |
| `stack` | `'A'`, `'AX'`, `'logA'`, `'logAX'` | `'AX'` | annotations only, or annotations + original features; `log` variants use log annotations |
| `n_splits` | int | 5 | folds for `'oof'` |
| `holdout_size` | float | 0.25 | annotated share for `'holdout'` |
| `multi_process` | bool | `False` | fit local classifiers in parallel processes |
| `random_state` | int or `None` | `None` | seed for splits |

HiStack needs at least three classes.

### Choosing a configuration

On the 80 held-out datasets of the paper:

* **Best macro F1:** LCL hierarchy of random forests, in-sample annotation, stack `AX`, logistic regression (the defaults above with `RandomForestClassifier`). It ranked first among all compared methods, including XGBoost, CatBoost, LightGBM, random forest and extra trees, at about 3× the training time of XGBoost.
* **Best accuracy:** LCPN hierarchy of extra trees, 5-fold out-of-fold annotation, stack `A`, logistic regression (`he_type='lcpn', annotation='oof', stack='A'` with `ExtraTreesClassifier`).
* Do not combine **extra trees with in-sample annotation**: fully grown trees without bootstrap fit their own training data perfectly, the in-sample annotations become nearly one-hot, and the meta-classifier learns to trust them. Use out-of-fold annotation with extra trees.

## Reproducing the paper

### From the released results (no training)

```bash
python experiments/analysis/reproduce_paper.py
```

This reads `data/` and `results/` and writes `stats.json` (all statistics reported in the paper) and the figures to `experiments/analysis/output/`.

### Re-running the experiments

```bash
cd experiments
python run_experiments.py
```

Settings are at the top of `run_experiments.py`:

* Development stage (full grid on the 20 development datasets): `SUBSET='dev20'`, `SELECTED=None`. Add `'hold'` to `ANNOT_MODES` for the holdout strategy.
* Held-out stage (80 datasets): `SUBSET='heldout80'`, `SELECTED=SELECTED_PAPER`, `META_INPUTS=['A', 'AX', 'X']`.
* Extension round: log-annotation inputs (`'logA'`, `'logAX'`), an MLP meta-classifier (`'mlp'`) and flat stacking baselines (`FLAT_STACKS=FLAT_STACKS_PAPER`: out-of-fold class probabilities of flat classifiers decoded by the same meta-classifiers). The settings for both stages are listed above `SELECTED_EXT` in the runner.

The runner prints a running summary (best configuration per family, mean F1/ACC/AUC, average rank, wins against XGBoost) after every dataset, resumes interrupted runs (`RESUME=1`), and saves the annotated stacks of every split (`SAVE_STACKS=1`). Datasets are downloaded from OpenML. To reproduce the paper's preprocessing exactly, clone [HiGEC](https://github.com/alagoz/higec) and set `HIGEC_PATH` to its folder so that its `loadOpenMLdata` and `get_score` are used:

```bash
export HIGEC_PATH=/path/to/higec
```

Protocol: 10 Monte Carlo cross-validation repetitions per dataset, stratified 80/20 splits with `random_state=r` (r = 0..9); macro F1, accuracy and one-vs-rest AUC; default hyperparameters, 100 estimators for the gradient-boosting models. On Windows, very large datasets can exhaust system resources when local classifiers are fitted in parallel processes; the runner then refits that tree in a single process.

## Repository structure

```
histack/                       Python package
  core.py                      HiStackClassifier
  hierarchy.py                 CCM-HAC hierarchy generation
  hier_struct.py               hierarchical model (LCPN/LCL/LCN, HE+, HE+F), from HiGEC
examples/quickstart.py
experiments/
  run_experiments.py           experiment runner of the paper
  clfs.py                      classifier configurations
  data_utils.py                OpenML loading and scoring
  analysis/reproduce_paper.py  statistics and figures of the paper
data/
  benchmark.csv                100 OpenML datasets (did, size, number of classes and features, dev/held-out split)
  fc_results.csv               flat classifiers (XGB, CATB, LGB, RF, ETC) on the same splits
results/                       per-dataset results (see results/README.md)
tests/test_histack.py
```

## Citation

If you use HiStack, please cite the paper above (the reference will be updated on publication) and HiGEC:

```bibtex
@article{alagoz2026higec,
  title   = {{HiGEC}: Hierarchy Generation and Exploitation for Enhanced Multi-Class Classification},
  author  = {Alag{\"o}z, Celal},
  journal = {Journal of Artificial Intelligence Research},
  volume  = {86},
  pages   = {Article 42},
  year    = {2026},
  doi     = {10.1613/jair.1.22925}
}
```

## License

MIT. See `LICENSE`.
