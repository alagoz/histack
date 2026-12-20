"""
HiStack (Hierarchy-Annotated Stacking) experiment runner.

Per dataset and per MCCV repetition r (80/20 stratified split, random_state=r):
  1. Hierarchy generation (HG) on the training split (CCM-HAC by default).
  2. HE+ base model (LCPN+ or LCL+) fitted on the full training split
       -> HE+ predictions on the test split                       config  <g>_<he>[<base>]+
       -> test annotations A_te = node probabilities on x_te (2k-2 columns)
  3. Training annotations A_tr, one set per mode in ANNOT_MODES:
       'oofK' K-fold out-of-fold | 'hold' single holdout ("1-fold") | 'ins' in-sample
     (test data is never used to build any annotation)
  4. HiStack: meta-classifier on the stack, one result per input in META_INPUTS:
       'A'  : annotations only (2k-2 columns)
       'AX' : annotations + original features [A, X]
       'logA', 'logAX' : the same with log annotations, log(clip(A, LOG_EPS, 1)) (Proposition 1)
       'X'  : original features only (control)
                                                                    config  ...+hs-<mode>-<inp>[<meta>]
  5. HE+F (optional): HiGEC fusion of HE+ with the flat classifier of the same type  config ...+f
  6. Flat stacking baselines (optional, FLAT_STACKS): out-of-fold class probabilities of flat
     classifiers, alone ('P') or with the original features ('PX'), decoded by a meta-classifier.
     These answer whether the gain needs the hierarchy or comes from stacking itself.
                                                                    config  flatstack-<bases>-<inp>[<meta>]

Annotated stacks (A_tr, A_te, row indices, labels) are saved per dataset and run in
STACK_FOLDER (npz, float32) for later comparison with PCA/LDA and other reductions.

After every dataset a running summary over the datasets finished so far is printed
(best configuration per family, mean F1/ACC/AUC, average rank, wins vs a reference FC).

Usage
  STAGE A (comprehensive comparison):  SUBSET='dev20',     SELECTED=None   (full grid)
  STAGE B (prominent configs vs FC):   SUBSET='heldout80', SELECTED=SELECTED_PAPER, META_INPUTS=['A','AX','X']
  RESUME=1 skips datasets already present in the output files.
"""
import os
import sys
sys.path.insert(1, '../utils')

import copy
import gc
import warnings
from time import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from histack.hier_struct import hier_binary_tree
from histack.hierarchy import ccm_hac_linkage
from clfs import clf_dict                    # dict: name -> unfitted sklearn-style classifier (experiments/clfs.py)
from data_utils import get_score, load_openml_dataset

# =============================================================================
# SETTINGS
# =============================================================================
SUBSET = 'dev20'            # 'dev20' | 'heldout80' | 'all100'
RESUME = 1                  # skip datasets already present in the output files
SAVE = 1
SAVE_STACKS = 1             # save annotated stacks (npz) for later dimension-reduction comparisons
STACK_RUNS = None           # None -> all K_RUN runs; or e.g. [0, 1, 2]
USE_TRY = 0                 # 1: a failing config is recorded as NaN instead of stopping
VERBOSE = 0                 # 0: one line per dataset + running summary; 1: + per-run timing; 2: + per-config scores
SUMMARY_TOP = 12            # rows in the "top configurations" part of the running summary
SUMMARY_REF = 'FC[XGB]'     # reference for win/loss counts in the running summary
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_CSV = os.path.join(HERE, '..', 'data', 'benchmark.csv')     # did, name, n_class, ..., split (dev / heldout)
FC_CSV = os.path.join(HERE, '..', 'data', 'fc_results.csv')       # flat-classifier results (running summary only)
FC_PROBA_PATH = None        # HE+F needs the flat classifier's test probabilities of the same splits:
                            # an HDF5 file per classifier with columns did, y_pred_probas (list of K_RUN arrays),
                            # dur_tr, dur_te (pandas HDF5, key 'df'), e.g. 'fc/fc_10r_{clf}.h5'. None -> the flat classifier
                            # is fitted here on the same split (same result, slower).
OUT_FOLDER = os.path.join(HERE, 'output', '')
STACK_FOLDER = os.path.join(OUT_FOLDER, 'stacks', '')
FC_SUMMARY = ['xgb', 'rf', 'etc', 'lgb', 'catb']   # FC columns of fc_results.csv shown in the running summary

DissLinkTypes = ['ccm[hac|complete]']
HeTypes = ['lcpn', 'lcl']
ClfNamesBase = ['xgb', 'etc', 'rf', 'lgb']
ClfNamesMeta = ['xgb', 'etc', 'rf', 'lgb', 'lr']      # HiStack meta-classifiers
RUN_PF = 1                  # 1: also evaluate HE+F (HiGEC fusion of HE+ with the flat classifier, alpha = 0.5)

# Training-annotation modes:
#   'oofK' : K-fold out-of-fold annotation of all training rows (K>=2), e.g. 'oof5'
#   'hold' : single holdout: tree fitted on (1-HOLD_VAL_SIZE) of x_tr annotates the rest;
#            meta-classifier is trained on that part only
#   'ins'  : in-sample annotation by the tree fitted on the full training split
ANNOT_MODES = ['oof5', 'ins']    # add 'hold' for the holdout strategy
HOLD_VAL_SIZE = 0.25
META_INPUTS = ['A', 'AX']    # add 'X' for the flat control (meta-classifier on original features only)
                             # add 'logA' / 'logAX' for log annotations (linear decoder of Proposition 1)
LOG_EPS = 1e-6               # clipping before the logarithm (tree ensembles output exact zeros)

# Flat stacking baselines: (name, flat base classifiers, input 'P' | 'PX'). Empty list -> none.
#   out-of-fold class probabilities (FLAT_STACK_FOLDS-fold, same seeds as HiStack) of each base,
#   concatenated, decoded by each meta-classifier in FLAT_STACK_META
FLAT_STACKS = []
FLAT_STACKS_PAPER = [('rf', ['rf'], 'P'), ('rf', ['rf'], 'PX'),
                     ('etc', ['etc'], 'P'), ('etc', ['etc'], 'PX'),
                     ('all4', ['xgb', 'rf', 'etc', 'lgb'], 'P'), ('all4', ['xgb', 'rf', 'etc', 'lgb'], 'PX')]
FLAT_STACK_META = ['lr']
FLAT_STACK_FOLDS = 5

# Meta-classifiers not in clf_dict (used only if the name is missing from clf_dict)
EXTRA_CLFS = {
    'lr': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
    'mlp': make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True,
                                                         max_iter=500, random_state=0)),
}

# Stage B: prominent configurations as (he, base, kind, second[, mode, inp])
#   ('lcpn','etc','hs','xgb','oof5','A')  HiStack  (mode/inp omitted -> all ANNOT_MODES x META_INPUTS)
#   ('lcpn','rf','base',None)             HE+ only
#   ('lcpn','xgb','pf',None)              HE+F
# None -> full grid
SELECTED = None
# Extension round (Neurocomputing version), run on top of the paper results with RESUME=0 and a new OUT_FOLDER:
#   SUBSET='dev20': SELECTED=None, ClfNamesMeta=['lr','mlp'], META_INPUTS=['A','AX','logA','logAX'],
#                   FLAT_STACKS=FLAT_STACKS_PAPER, FLAT_STACK_META=['lr','mlp']
#   SUBSET='heldout80': SELECTED=SELECTED_EXT, META_INPUTS as above, FLAT_STACKS=FLAT_STACKS_PAPER,
#                   FLAT_STACK_META=['lr','mlp']
SELECTED_EXT = [
    ('lcl', 'rf', 'hs', 'lr', 'ins', 'logAX'), ('lcl', 'rf', 'hs', 'lr', 'ins', 'logA'),
    ('lcl', 'rf', 'hs', 'mlp', 'ins', 'AX'), ('lcl', 'rf', 'hs', 'mlp', 'ins', 'logAX'),
    ('lcpn', 'etc', 'hs', 'lr', 'oof5', 'logA'), ('lcpn', 'etc', 'hs', 'mlp', 'oof5', 'A'),
    ('lcpn', 'etc', 'hs', 'mlp', 'oof5', 'logA'),
]
# Held-out stage of the paper (SUBSET='heldout80', META_INPUTS=['A','AX','X']):
SELECTED_PAPER = [
    ('lcl', 'rf', 'base', None), ('lcl', 'rf', 'pf', None),
    ('lcl', 'rf', 'hs', 'lr', 'ins', 'A'), ('lcl', 'rf', 'hs', 'lr', 'ins', 'AX'), ('lcl', 'rf', 'hs', 'lr', 'ins', 'X'),
    ('lcl', 'rf', 'hs', 'lr', 'oof5', 'AX'),
    ('lcl', 'etc', 'base', None), ('lcl', 'etc', 'pf', None),
    ('lcl', 'etc', 'hs', 'xgb', 'oof5', 'A'), ('lcl', 'etc', 'hs', 'xgb', 'oof5', 'AX'), ('lcl', 'etc', 'hs', 'xgb', 'ins', 'AX'),
    ('lcpn', 'rf', 'base', None), ('lcpn', 'rf', 'pf', None),
    ('lcpn', 'rf', 'hs', 'lr', 'ins', 'A'), ('lcpn', 'rf', 'hs', 'lr', 'ins', 'AX'),
    ('lcpn', 'etc', 'base', None), ('lcpn', 'etc', 'pf', None),
    ('lcpn', 'etc', 'hs', 'lr', 'oof5', 'A'), ('lcpn', 'etc', 'hs', 'lr', 'oof5', 'AX'),
    ('lcpn', 'xgb', 'base', None), ('lcpn', 'xgb', 'pf', None),
]

K_RUN = 10
TEST_SIZE = 0.2
MULTI_PROCESS = 1
MP_MAX_ROWS = None          # None: always try multi-process (fallback to single process only on failure);
                            # e.g. 50000: tree fits on more training rows than this run in a single process
                            # (multi-process fits of big RF/ETC trees can exhaust Windows resources, WinError 1450)
SINGLE_PROC_N_JOBS = -1     # in single-process fits, let the classifier itself use all cores (n_jobs)
Metrics = ['f1', 'acc', 'auc']
fTypes = Metrics + ['dur']


# =============================================================================
# CONFIGURATION HELPERS
# =============================================================================
def conf_name(g, he, base, kind, second=None, mode=None, inp=None):
    root = f'{g}_{he}[{base}]+'
    if kind == 'base':
        return root
    if kind == 'hs':
        return root + f'hs-{mode}-{inp}[{second}]'
    return root + 'f'


def short_name(col):
    """'mean_ccm[hac|complete]_lcpn[etc]+hs-oof5-A[xgb]' -> 'HiStack-oof5-A-LCPN[ETC>XGB]'."""
    c = col
    for p in ('mean_', 'total_'):
        if c.startswith(p):
            c = c[len(p):]
    if c.startswith('flatstack-'):
        _, name, rest = c.split('-', 2)
        inp, meta = rest.split('[')
        return f'FlatStack-{inp}-{name.upper()}>{meta[:-1].upper()}'
    c = c.split('_', 1)[1] if '_' in c else c          # drop HG prefix
    he, rest = c.split('[', 1)
    base, tail = rest.split(']+', 1)
    he, base = he.upper(), base.upper()
    if tail == '':
        return f'{he}+[{base}]'
    if tail.startswith('hs-'):
        _, mode, rest2 = tail.split('-', 2)
        inp, meta = rest2.split('[')
        return f'HiStack-{mode}-{inp}-{he}[{base}>{meta[:-1].upper()}]'
    return f'{he}+F[{base}]'


def family(short):
    if short.startswith('FC['):
        return 'FC'
    if short.startswith('FlatStack-'):
        return 'FlatStack'
    if short.startswith('HiStack-'):
        return 'HiStack-' + '-'.join(short.split('-')[1:3])
    return 'HE+F' if '+F[' in short else 'HE+'


def build_plan():
    """{he: {base: {'base': bool, 'hs': [(meta, mode, inp), ...], 'pf': [...]}}}"""
    all_hs = [(m, md, i) for md in ANNOT_MODES for i in META_INPUTS for m in ClfNamesMeta]
    plan = {}
    if SELECTED is None:
        for he in HeTypes:
            plan[he] = {b: {'base': True, 'hs': list(all_hs),
                            'pf': [b] if RUN_PF else []} for b in ClfNamesBase}
        return plan
    for item in SELECTED:
        he, b, kind, s = item[:4]
        p = plan.setdefault(he, {}).setdefault(b, {'base': False, 'hs': [], 'pf': []})
        if kind == 'base':
            p['base'] = True
        elif kind == 'hs':
            modes = [item[4]] if len(item) > 4 and item[4] else ANNOT_MODES
            inps = [item[5]] if len(item) > 5 and item[5] else META_INPUTS
            p['hs'] += [(s, md, i) for md in modes for i in inps if (s, md, i) not in p['hs']]
        elif kind == 'pf' and RUN_PF:
            p['pf'] = [b]           # HE+F fuses with the flat classifier of the same type as the base
    return plan


def retrieve_path(ftype):
    hg_ = '-'.join([g.replace('|', '-').replace('[', '').replace(']', '') for g in DissLinkTypes])
    tag = 'grid' if SELECTED is None else f'sel{len(SELECTED)}'
    return (f'{OUT_FOLDER}bench-{SUBSET}_histack-{"-".join(ANNOT_MODES)}-{"-".join(META_INPUTS)}_'
            f'{hg_}_{"-".join(HeTypes)}_base[{"-".join(ClfNamesBase)}]_meta[{"-".join(ClfNamesMeta)}]_'
            f'{"hef" if RUN_PF else "nohef"}_{"fs" + str(len(FLAT_STACKS)) + "_" if FLAT_STACKS else ""}{tag}_{ftype}.pkl')


def make_clf(name, n_jobs=None):
    if name in clf_dict:
        clf = copy.deepcopy(clf_dict[name])
    elif name in EXTRA_CLFS:
        clf = clone(EXTRA_CLFS[name])
    else:
        raise KeyError(f'classifier {name} is neither in clf_dict nor in EXTRA_CLFS')
    if n_jobs is not None:
        try:
            if 'n_jobs' in clf.get_params():
                clf.set_params(n_jobs=n_jobs)
        except Exception:
            pass
    return clf


_FIT_LOG = {'single': 0, 'fallback': 0}


def _is_mp_failure(e):
    name = type(e).__name__
    return isinstance(e, (OSError, MemoryError)) or name in ('BrokenProcessPool', 'TerminatedWorkerError', 'PicklingError')


def fit_tree(make_tree, clfname, x, he_type):
    """Fit a hierarchy tree; multi-process for small data, single-process (classifier n_jobs=-1)
    for large data or when the multi-process fit fails. Returns the fitted tree."""
    use_mp = bool(MULTI_PROCESS) and (MP_MAX_ROWS is None or len(x) <= MP_MAX_ROWS)
    if use_mp:
        tree = make_tree()
        try:
            tree.fit(make_clf(clfname), x, he_type=he_type, multi_process=True)
            return tree
        except Exception as e:
            if not _is_mp_failure(e):
                raise
            print(f'\n   !! multi-process fit failed ({type(e).__name__}: {str(e)[:80]}); retrying in a single process')
            _FIT_LOG['fallback'] += 1
            del tree
            gc.collect()
    _FIT_LOG['single'] += 1
    tree = make_tree()
    tree.fit(make_clf(clfname, n_jobs=SINGLE_PROC_N_JOBS), x, he_type=he_type, multi_process=False)
    return tree


def benchmark_table():
    """Benchmark of the paper (100 OpenML datasets) with the FC results used in the running summary."""
    df = pd.read_csv(BENCH_CSV)
    fc = pd.read_csv(FC_CSV)
    df = df.merge(fc, on='did', how='left')
    if SUBSET == 'dev20':
        df = df[df['split'] == 'dev']
    elif SUBSET == 'heldout80':
        df = df[df['split'] == 'heldout']
    return df.reset_index(drop=True)


# =============================================================================
# DATA / HIERARCHY
# =============================================================================
def load_dset(did_):
    (X_num, X_cat), y = load_openml_dataset(dset_id=did_, clean_nan=True, nan_percent_thres=10,
                                            min_class_size=5, verbose=0)
    X = np.c_[X_num, X_cat].astype(float)
    y = np.array(y)
    return X, y


def gen_hier(g_, x_tr, y_tr):
    """Class hierarchy on the training split. Only CCM-HAC with complete linkage ships with this
    repository; other HiGEC generators are available at https://github.com/alagoz/higec."""
    if g_ != 'ccm[hac|complete]':
        raise NotImplementedError(f'{g_}: use the HiGEC repository for other hierarchy generators')
    t0 = time()
    Z = ccm_hac_linkage(x_tr, y_tr, metric='euclidean', method='complete')
    return Z, None, time() - t0


def new_tree(Z, PNs, y_train, y_test):
    return hier_binary_tree(pnodes=PNs, y_train=y_train, y_test=y_test, link_mat=Z)


# =============================================================================
# ANNOTATION
# =============================================================================
def train_annotations(mode, tree_full, Z, PNs, clfname, x_tr, y_tr, y_te, he_type, seed):
    """Return (A_tr, rows): annotations and the x_tr row indices they belong to."""
    all_rows = np.arange(len(y_tr))
    if mode == 'ins':
        tree_full.predict(x_tr, he_type=he_type)
        return np.asarray(tree_full.pred_proba_all).copy(), all_rows
    if mode == 'hold':
        tr_i, va_i = train_test_split(all_rows, test_size=HOLD_VAL_SIZE, random_state=seed, stratify=y_tr)
        t = fit_tree(lambda: new_tree(Z, PNs, y_tr[tr_i], y_te), clfname, x_tr[tr_i], he_type)
        t.predict(x_tr[va_i], he_type=he_type)
        A = np.asarray(t.pred_proba_all).copy()
        del t
        return A, va_i
    if mode.startswith('oof'):
        return oof_annotations(Z, PNs, clfname, x_tr, y_tr, y_te, he_type, seed, int(mode[3:])), all_rows
    raise ValueError(f'unknown annotation mode {mode}')


def oof_annotations(Z, PNs, clfname, x_tr, y_tr, y_te, he_type, seed, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    A_tr = None
    for tr_i, va_i in skf.split(x_tr, y_tr):
        t = fit_tree(lambda: new_tree(Z, PNs, y_tr[tr_i], y_te), clfname, x_tr[tr_i], he_type)
        t.predict(x_tr[va_i], he_type=he_type)
        P = np.asarray(t.pred_proba_all).copy()
        del t
        gc.collect()
        if A_tr is None:
            A_tr = np.full((len(x_tr), P.shape[1]), np.nan)
        A_tr[va_i] = P
    assert not np.isnan(A_tr).any(), 'OOF annotation left rows empty'
    return A_tr


def meta_input(inp, A, X_rows):
    """'A' annotations only | 'AX' annotations + original features | 'X' original features only (control)
    'logA' / 'logAX': as 'A' / 'AX' with log(clip(A, LOG_EPS, 1))."""
    if inp == 'X':
        return X_rows
    if inp.startswith('log'):
        A = np.log(np.clip(A, LOG_EPS, 1.0))
        inp = inp[3:]
    if inp == 'A':
        return A
    return np.c_[A, X_rows]


def flat_oof_proba(clfname, x_tr, y_tr, x_te, n_class, seed):
    """Out-of-fold training probabilities and full-fit test probabilities of one flat classifier."""
    P_tr = np.zeros((len(y_tr), n_class))
    t0 = time()
    for f_tr, f_va in StratifiedKFold(FLAT_STACK_FOLDS, shuffle=True, random_state=seed).split(x_tr, y_tr):
        clf = make_clf(clfname, n_jobs=SINGLE_PROC_N_JOBS).fit(x_tr[f_tr], y_tr[f_tr])
        P_tr[np.ix_(f_va, clf.classes_.astype(int))] = clf.predict_proba(x_tr[f_va])
    d_oof = time() - t0
    t0 = time()
    clf = make_clf(clfname, n_jobs=SINGLE_PROC_N_JOBS).fit(x_tr, y_tr)
    P_te = np.zeros((len(x_te), n_class))
    P_te[:, clf.classes_.astype(int)] = clf.predict_proba(x_te)
    return P_tr, P_te, d_oof, time() - t0


def flatstack_name(name, inp, meta):
    return f'flatstack-{name}-{inp}[{meta}]'


# =============================================================================
# FLAT-CLASSIFIER CACHE FOR HE+F
# =============================================================================
_FC_CACHE = {}
_FC_DF = {}


def get_fc(clfname, did_, r_=None, x_tr=None, y_tr=None, x_te=None):
    """Flat-classifier test probabilities for HE+F: precomputed (FC_PROBA_PATH) or fitted here."""
    if FC_PROBA_PATH is None:
        key = (clfname, did_, r_)
        if key not in _FC_CACHE:
            clf = make_clf(clfname, n_jobs=SINGLE_PROC_N_JOBS)
            t0 = time(); clf.fit(x_tr, y_tr); d_tr = time() - t0
            t0 = time(); P = clf.predict_proba(x_te); d_te = time() - t0
            _FC_CACHE.clear()                      # keep only the current split in memory
            _FC_CACHE[key] = dict(proba=P, dur_tr=d_tr, dur_te=d_te)
        return _FC_CACHE[key]
    key = (clfname, did_)
    if key not in _FC_DF:
        if clfname not in _FC_DF:
            _FC_DF[clfname] = pd.read_hdf(FC_PROBA_PATH.format(clf=clfname), 'df')
    df_fc = _FC_DF[clfname]
    dids = pd.to_numeric(df_fc['did'], errors='coerce')
    hit = df_fc.index[dids == did_]
    if len(hit) == 0:
        raise KeyError(f'did {did_} not found in {FC_PROBA_PATH.format(clf=clfname)}')
    i = hit[0]
    return dict(proba=df_fc.at[i, 'y_pred_probas'][r_],
                dur_tr=float(df_fc.at[i, 'dur_tr']), dur_te=float(df_fc.at[i, 'dur_te']))


# =============================================================================
# ONE DATASET
# =============================================================================
def run_dataset(did_, name_, plan):
    X, y = load_dset(did_)
    n_class = len(np.unique(y))
    _FIT_LOG['single'] = 0; _FIT_LOG['fallback'] = 0
    idx_all = np.arange(len(y))
    stack_runs = range(K_RUN) if STACK_RUNS is None else STACK_RUNS

    scores, durs = {}, {}

    def add_score(conf, y_pred, y_proba, y_true):
        for m in Metrics:
            s = np.nan if y_pred is None else get_score(y_true, y_pred=y_pred, pred_proba=y_proba, eval_metric=m)
            scores.setdefault(conf, {}).setdefault(m, []).append(s)
        if VERBOSE >= 2 and y_pred is not None:
            print(f'   {short_name(conf)} ' + ' '.join(f'{m}:{scores[conf][m][-1]:.4f}' for m in Metrics))

    def add_dur(col, val):
        durs.setdefault(col, []).append(val)

    def guarded(fn, *a):
        if not USE_TRY:
            return fn(*a)
        try:
            return fn(*a)
        except Exception as e:
            print(f'\n   !! {getattr(fn, "__name__", "fn")}: {e}')
            return None

    for r_ in range(K_RUN):
        t_run = time()
        tr_idx, te_idx = train_test_split(idx_all, test_size=TEST_SIZE, random_state=r_, stratify=y)
        x_tr, x_te, y_tr, y_te = X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]
        stack = {'tr_idx': tr_idx.astype(np.int32), 'te_idx': te_idx.astype(np.int32),
                 'y_tr': y_tr, 'y_te': y_te} if (SAVE_STACKS and r_ in stack_runs) else None

        for g_ in DissLinkTypes:
            Z, PNs, dur_hg = gen_hier(g_, x_tr, y_tr)
            add_dur(g_, dur_hg)

            for e_, bases in plan.items():
                hc_ts, hc_pf = e_ + '+', e_ + '+f'
                chain_pf = 'avg' if hc_pf == 'lcn+f' else 'prd'

                for b_, todo in bases.items():
                    base_conf = conf_name(g_, e_, b_, 'base')
                    skey = f'{g_.split("[")[0]}_{e_}_{b_}'

                    # ---- HE+ base ----
                    def fit_base():
                        t0 = time()
                        tree = fit_tree(lambda: new_tree(Z, PNs, y_tr, y_te), b_, x_tr, hc_ts)
                        d_tr = time() - t0
                        t0 = time()
                        y_pred = tree.predict(x_te, he_type=hc_ts)
                        d_te = time() - t0
                        y_proba = tree.predict_proba(x_te, he_type=hc_ts)
                        return tree, y_pred, y_proba, np.asarray(tree.pred_proba_all).copy(), d_tr, d_te
                    out = guarded(fit_base)
                    if out is None:
                        tree, A_te = None, None
                        add_score(base_conf, None, None, y_te)
                        add_dur('tr_' + base_conf, np.nan); add_dur('te_' + base_conf, np.nan)
                    else:
                        tree, y_pred, y_proba, A_te, d_tr, d_te = out
                        add_score(base_conf, y_pred, y_proba, y_te)
                        add_dur('tr_' + base_conf, d_tr); add_dur('te_' + base_conf, d_te)
                        if stack is not None:
                            stack[f'{skey}_Ate'] = A_te.astype(np.float32)

                    modes = sorted({md for (_, md, _) in todo['hs']}, key=ANNOT_MODES.index)
                    anns = {}            # mode -> (A_tr, rows) or None
                    d_anns = {}

                    # ---- in-sample annotation needs the full tree: do it now ----
                    if 'ins' in modes and tree is not None:
                        t0 = time()
                        anns['ins'] = guarded(train_annotations, 'ins', tree, Z, PNs, b_, x_tr, y_tr, y_te, hc_ts, r_)
                        d_anns['ins'] = time() - t0

                    # ---- HE+F (also needs the full tree) ----
                    for p_ in todo['pf']:
                        conf = conf_name(g_, e_, b_, 'pf', p_)
                        if tree is None:
                            add_score(conf, None, None, y_te)
                            continue

                        def fit_pf():
                            fc = get_fc(p_, did_, r_, x_tr, y_tr, x_te)
                            add_dur('fc-tr_' + conf, fc['dur_tr']); add_dur('fc-te_' + conf, fc['dur_te'])
                            tree.pred_proba_fc = fc['proba']
                            y_pred = tree.predict(x_te, he_type=hc_pf, chain_type=chain_pf)
                            return y_pred, tree.predict_proba(x_te, he_type=hc_pf)
                        out = guarded(fit_pf)
                        add_score(conf, *(out if out is not None else (None, None)), y_te)

                    # ---- release the full tree before fold/holdout trees and meta-classifiers ----
                    base_ok = tree is not None
                    tree = None
                    out = None
                    gc.collect()

                    # ---- annotations per mode, then meta-classifiers per input ----
                    for mode in modes:
                        if mode == 'ins':
                            ann, d_ann = anns.pop('ins', None), d_anns.get('ins', np.nan)
                        else:
                            ann, d_ann = None, np.nan
                            if base_ok:
                                t0 = time()
                                ann = guarded(train_annotations, mode, None, Z, PNs, b_, x_tr, y_tr, y_te, hc_ts, r_)
                                d_ann = time() - t0
                        if ann is None:
                            d_ann = np.nan
                        elif ann[0].shape[1] != A_te.shape[1]:
                            raise ValueError(f'annotation width mismatch {ann[0].shape} vs {A_te.shape}')
                        add_dur(f'ann-{mode}_' + base_conf, d_ann)
                        if ann is not None and stack is not None:
                            stack[f'{skey}_{mode}_Atr'] = ann[0].astype(np.float32)
                            stack[f'{skey}_{mode}_rows'] = ann[1].astype(np.int32)

                        for (t_, md, inp) in todo['hs']:
                            if md != mode:
                                continue
                            conf = conf_name(g_, e_, b_, 'hs', t_, mode, inp)
                            if ann is None:
                                add_score(conf, None, None, y_te)
                                add_dur('tr_' + conf, np.nan); add_dur('te_' + conf, np.nan)
                                continue
                            A_tr, rows = ann

                            def fit_meta():
                                Ztr = meta_input(inp, A_tr, x_tr[rows])
                                Zte = meta_input(inp, A_te, x_te)
                                clf = make_clf(t_)
                                t0 = time(); clf.fit(Ztr, y_tr[rows]); d_tr = time() - t0
                                t0 = time(); y_pred = clf.predict(Zte); d_te = time() - t0
                                return y_pred, clf.predict_proba(Zte), d_tr, d_te
                            out = guarded(fit_meta)
                            if out is None:
                                add_score(conf, None, None, y_te)
                                add_dur('tr_' + conf, np.nan); add_dur('te_' + conf, np.nan)
                            else:
                                y_pred, y_proba, d_tr, d_te = out
                                add_score(conf, y_pred, y_proba, y_te)
                                add_dur('tr_' + conf, d_tr); add_dur('te_' + conf, d_te)
                            out = None
                            gc.collect()       # free the (possibly multi-GB) fitted meta-classifier
                        ann = None

        # ---- flat stacking baselines ----
        if FLAT_STACKS:
            probs = {}
            for b_ in sorted({b for (_, bs, _) in FLAT_STACKS for b in bs}):
                out = guarded(flat_oof_proba, b_, x_tr, y_tr, x_te, n_class, r_)
                probs[b_] = out
                add_dur(f'fs-oof_{b_}', np.nan if out is None else out[2])
                add_dur(f'fs-full_{b_}', np.nan if out is None else out[3])
            for (name, bs, inp) in FLAT_STACKS:
                ok = all(probs[b] is not None for b in bs)
                for t_ in FLAT_STACK_META:
                    conf = flatstack_name(name, inp, t_)
                    if not ok:
                        add_score(conf, None, None, y_te)
                        add_dur('tr_' + conf, np.nan); add_dur('te_' + conf, np.nan)
                        continue
                    P_tr = np.hstack([probs[b][0] for b in bs]); P_te = np.hstack([probs[b][1] for b in bs])

                    def fit_fs():
                        Ztr = P_tr if inp == 'P' else np.c_[P_tr, x_tr]
                        Zte = P_te if inp == 'P' else np.c_[P_te, x_te]
                        clf = make_clf(t_)
                        t0 = time(); clf.fit(Ztr, y_tr); d_tr = time() - t0
                        t0 = time(); y_pred = clf.predict(Zte); d_te = time() - t0
                        return y_pred, clf.predict_proba(Zte), d_tr, d_te
                    out = guarded(fit_fs)
                    if out is None:
                        add_score(conf, None, None, y_te)
                        add_dur('tr_' + conf, np.nan); add_dur('te_' + conf, np.nan)
                    else:
                        add_score(conf, out[0], out[1], y_te)
                        add_dur('tr_' + conf, out[2]); add_dur('te_' + conf, out[3])
            probs = None
            gc.collect()

        if stack is not None:
            os.makedirs(STACK_FOLDER, exist_ok=True)
            np.savez_compressed(f'{STACK_FOLDER}{SUBSET}_did{did_}_r{r_}.npz', **stack)
        if VERBOSE >= 1:
            print(f'\r   run {r_ + 1}/{K_RUN} done in {time() - t_run:.1f} s', end='')
    if VERBOSE >= 1:
        print()

    # ---- aggregate ----
    meta = {'name': name_, 'did': did_, 'n_class': n_class}
    rows = {m: dict(meta) for m in fTypes}
    for conf, d in scores.items():
        for m in Metrics:
            v = np.array(d[m], dtype=float)
            rows[m][f'mean_{conf}'] = np.nanmean(v) if np.isfinite(v).any() else np.nan
            rows[m][f'scores_{conf}'] = list(d[m])
    med = {c: (np.nanmedian(v) if np.isfinite(np.array(v, dtype=float)).any() else np.nan) for c, v in durs.items()}
    rows['dur'].update(med)
    rows['dur']['n_fit_singleproc'] = _FIT_LOG['single']
    rows['dur']['n_fit_mp_fallback'] = _FIT_LOG['fallback']

    for g_ in DissLinkTypes:
        for e_, bases in plan.items():
            for b_, todo in bases.items():
                bc = conf_name(g_, e_, b_, 'base')
                base_tot = med.get(g_, np.nan) + med.get('tr_' + bc, np.nan) + med.get('te_' + bc, np.nan)
                rows['dur'][f'total_{bc}'] = base_tot
                for (t_, md, inp) in todo['hs']:
                    c = conf_name(g_, e_, b_, 'hs', t_, md, inp)
                    rows['dur'][f'total_{c}'] = (base_tot + med.get(f'ann-{md}_' + bc, np.nan)
                                                 + med.get('tr_' + c, np.nan) + med.get('te_' + c, np.nan))
                for p_ in todo['pf']:
                    c = conf_name(g_, e_, b_, 'pf', p_)
                    rows['dur'][f'total_{c}'] = (base_tot + med.get('fc-tr_' + c, np.nan)
                                                 + med.get('fc-te_' + c, np.nan))
    for (name, bs, inp) in FLAT_STACKS:
        base_tot = sum(med.get(f'fs-oof_{b}', np.nan) + med.get(f'fs-full_{b}', np.nan) for b in bs)
        for t_ in FLAT_STACK_META:
            c = flatstack_name(name, inp, t_)
            rows['dur'][f'total_{c}'] = base_tot + med.get('tr_' + c, np.nan) + med.get('te_' + c, np.nan)
    return rows


# =============================================================================
# RUNNING SUMMARY
# =============================================================================
def running_summary(dfs, bench):
    f1 = dfs['f1']
    if not len(f1):
        return
    dids = f1['did'].astype(int).values
    tabs = {}
    for m in Metrics:
        df = dfs[m]
        cols = [c for c in df.columns if c.startswith('mean_')]
        t = df[cols].astype(float).copy()
        t.columns = [short_name(c) for c in cols]
        b = bench.set_index('did')
        for c in FC_SUMMARY:
            col = f'mean_{m}_{c}'
            if col in b.columns:
                t[f'FC[{c.upper()}]'] = b.loc[dids, col].values
        tabs[m] = t
    dur = dfs['dur']
    tcols = [c for c in dur.columns if c.startswith('total_')]
    td = dur[tcols].astype(float).copy(); td.columns = [short_name(c) for c in tcols]
    b = bench.set_index('did')
    for c in FC_SUMMARY:
        if f'dur_total_{c}' in b.columns:
            td[f'FC[{c.upper()}]'] = b.loc[dids, f'dur_total_{c}'].values

    f = tabs['f1']
    summ = pd.DataFrame({'F1': f.mean(), 'ACC': tabs['acc'].mean(), 'AUC': tabs['auc'].mean(),
                         'rank': f.rank(axis=1, ascending=False).mean(),
                         'sec': td.reindex(columns=f.columns).median()})
    if SUMMARY_REF in f.columns:
        diff = f.sub(f[SUMMARY_REF], axis=0)
        summ['W/L'] = [f'{int((diff[c] > 1e-9).sum())}/{int((diff[c] < -1e-9).sum())}' for c in f.columns]
    summ['family'] = [family(c) for c in summ.index]

    pd.set_option('display.width', 200)
    line = '=' * 100
    print(f'\n{line}\nRUNNING SUMMARY  {len(f)} datasets  |  {f.shape[1]} configurations  |  '
          f'W/L vs {SUMMARY_REF} (F1)  |  sec = median total runtime')
    best = summ.loc[summ.groupby('family')['F1'].idxmax()].sort_values('F1', ascending=False)
    print('-- best per family (by mean F1)')
    print(best[['family', 'F1', 'ACC', 'AUC', 'rank', 'W/L', 'sec']].round(4).to_string())
    print(f'-- top {SUMMARY_TOP} by average F1 rank')
    print(summ.sort_values('rank').head(SUMMARY_TOP)[['F1', 'ACC', 'AUC', 'rank', 'W/L', 'sec']].round(4).to_string())
    print(line + '\n')


# =============================================================================
# I/O
# =============================================================================
def read_existing():
    dfs = {}
    for f in fTypes:
        p = retrieve_path(f)
        dfs[f] = pd.read_pickle(p) if (RESUME and os.path.exists(p)) else pd.DataFrame()
    return dfs


def append_and_save(dfs, rows):
    for f in fTypes:
        new = pd.DataFrame([rows[f]]).set_index('did', drop=False)
        old = dfs[f]
        if len(old):
            old = old[old['did'] != rows[f]['did']]
        df = pd.concat([old, new], axis=0)
        for c in df.columns:
            if c.startswith('scores_'):
                df[c] = df[c].astype(object)
        dfs[f] = df
        if SAVE:
            os.makedirs(OUT_FOLDER, exist_ok=True)
            df.to_pickle(retrieve_path(f))                       # full table incl. per-run scores
            df[[c for c in df.columns if not c.startswith('scores_')]].to_csv(
                retrieve_path(f)[:-4] + '.csv', index=False)       # per-dataset means / durations
    return dfs


def write_summary(dfs):
    if not SAVE:
        return
    for f in fTypes:
        df = dfs[f]
        if not len(df):
            continue
        cols = [c for c in df.columns if c.startswith('mean_') or c.startswith('total_')]
        agg = df[cols].astype(float).sum() if f == 'dur' else df[cols].astype(float).mean()
        agg.to_frame('value').to_csv(retrieve_path(f)[:-4] + '_summary.csv')


# =============================================================================
# MAIN
# =============================================================================
def main():
    plan = build_plan()
    bench = benchmark_table()
    dfs = read_existing()
    done = set(dfs['f1']['did'].astype(int)) if len(dfs['f1']) else set()
    n_hs = sum(len(t['hs']) for b in plan.values() for t in b.values())
    print(f'HiStack | SUBSET={SUBSET}: {len(bench)} datasets ({len(done)} done) | HE={list(plan)} | '
          f'modes={ANNOT_MODES} | inputs={META_INPUTS} | meta={ClfNamesMeta} | {n_hs} HiStack configs')
    if done:
        running_summary(dfs, bench)

    t_all = time()
    for i, row in bench.iterrows():
        did_, name_ = int(row['did']), row['name']
        if did_ in done:
            continue
        t0 = time()
        rows = run_dataset(did_, name_, plan)
        dfs = append_and_save(dfs, rows)
        print(f'[{len(dfs["f1"])}/{len(bench)}] {name_} (did {did_}, k={rows["f1"]["n_class"]}) '
              f'finished in {(time() - t0) / 60:.1f} min'
              + (f'  [single-process tree fits: {rows["dur"]["n_fit_singleproc"]}, '
                 f'MP fallbacks: {rows["dur"]["n_fit_mp_fallback"]}]' if rows["dur"]["n_fit_singleproc"] else ''))
        running_summary(dfs, bench)
    write_summary(dfs)
    print(f'finished in {(time() - t_all) / 60:.1f} min')
    return dfs


if __name__ == '__main__':     # required on Windows because tree.fit may spawn processes
    main()
