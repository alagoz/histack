# Result files

Per-dataset means over 10 Monte Carlo cross-validation repetitions (stratified 80/20 splits,
`random_state = r`, r = 0..9). One file per metric: `*_f1.csv` (macro F1), `*_acc.csv`
(accuracy), `*_auc.csv` (one-vs-rest AUC, weighted), `*_dur.csv` (median seconds per repetition).

| File | Datasets | Contents |
|---|---|---|
| `dev20_annotation_strategies_*` | 20 development | stack A, tree-ensemble meta-classifiers, annotation strategies in-sample (`ins`), holdout (`hold`) and 5-fold out-of-fold (`oof5`) |
| `dev20_grid_*` | 20 development | full grid: HE+ and HE+F for 2 schemes x 4 base classifiers, 160 HiStack configurations (`ins`/`oof5` x `A`/`AX` x 2 schemes x 4 bases x 5 metas) |
| `dev20_control_X_*` | 20 development | meta-classifiers trained on the original features only (`X`) |
| `heldout80_*` | 80 held-out | the configurations selected on the development set, controls and ablations |

Column names: `ccm[hac|complete]_<scheme>[<base>]` followed by
`+` (HE+), `+f` (HE+F, fusion with the flat classifier of the same type) or
`+hs-<annotation>-<stack>[<meta>]` (HiStack). In `*_dur.csv`, `total_<config>` is the total
training + prediction time; `tr_`, `te_` and `ann-<annotation>_` columns give the parts.

Flat-classifier results of the same splits are in `../data/fc_results.csv`.
