"""
Reproduce all statistics, tables and figures of the HiStack paper from the released result files.

    python experiments/analysis/reproduce_paper.py            # writes to experiments/analysis/output/

Inputs (relative to the repository root):
    data/benchmark.csv, data/fc_results.csv
    results/dev20_annotation_strategies_*.csv   annotation strategies I / H / O (stack A)
    results/dev20_grid_*.csv                    full development grid (160 HiStack configurations)
    results/dev20_control_X_*.csv               meta-classifiers on the original features only
    results/heldout80_*.csv                     selected configurations on the 80 held-out datasets
"""
import itertools, json, os, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RES, DATA = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'data')
OUT = os.path.join(os.path.dirname(__file__), 'output'); os.makedirs(OUT, exist_ok=True)
FCS = ['xgb', 'catb', 'lgb', 'rf', 'etc']
METRICS = ['f1', 'acc', 'auc']

# --------------------------------------------------------------------------- naming
def short(col):
    """'ccm[hac|complete]_lcl[rf]+hs-ins-AX[lr]' -> 'HiStack-ins-AX-LCL[RF>LR]'."""
    c = col.split('_', 1)[1] if col.startswith('ccm') else col
    for p in ('total_',):
        if c.startswith(p): c = c[len(p):].split('_', 1)[1]
    he, rest = c.split('[', 1); base, tail = rest.split(']+', 1); he, base = he.upper(), base.upper()
    if tail == '': return f'{he}+[{base}]'
    if tail.startswith('hs-'):
        _, mode, rest2 = tail.split('-', 2); inp, meta = rest2.split('[')
        return f'HiStack-{mode}-{inp}-{he}[{base}>{meta[:-1].upper()}]'
    return f'{he}+F[{base}]'

def lab(c):
    m = re.match(r'HiStack-(ins|oof5|hold)-(AX|A|X)-(LCL|LCPN)\[(\w+)>(\w+)\]', c)
    if m:
        md, inp, he, b, t = m.groups(); code = {'ins': 'I', 'oof5': 'O', 'hold': 'H'}[md]
        return f'HS-{code}-{inp}: {he}[{b}]→{t}'
    return c[3:-1] if c.startswith('FC[') else c

# --------------------------------------------------------------------------- loading
bench = pd.read_csv(os.path.join(DATA, 'benchmark.csv')).set_index('did')
fc = pd.read_csv(os.path.join(DATA, 'fc_results.csv')).set_index('did')

def load(name, with_fc=True):
    T = {}
    for m in METRICS:
        d = pd.read_csv(os.path.join(RES, f'{name}_{m}.csv')).set_index('did')
        t = d[[c for c in d.columns if c.startswith('ccm')]].astype(float); t.columns = [short(c) for c in t.columns]
        if with_fc:
            t = pd.concat([t, pd.DataFrame({f'FC[{c.upper()}]': fc.loc[t.index, f'mean_{m}_{c}'].values for c in FCS}, index=t.index)], axis=1)
        T[m] = t
    d = pd.read_csv(os.path.join(RES, f'{name}_dur.csv')).set_index('did')
    t = d[[c for c in d.columns if c.startswith('total_')]].astype(float); t.columns = [short(c[6:]) for c in t.columns]
    if with_fc:
        t = pd.concat([t, pd.DataFrame({f'FC[{c.upper()}]': fc.loc[t.index, f'dur_total_{c}'].values for c in FCS}, index=t.index)], axis=1)
    T['dur'] = t; T['raw_dur'] = d
    return T

A = load('dev20_annotation_strategies')
G = load('dev20_grid'); C = load('dev20_control_X', with_fc=False)
for m in METRICS: G[m] = pd.concat([G[m], C[m][[c for c in C[m].columns if '-X-' in c]]], axis=1)
H = load('heldout80')

# --------------------------------------------------------------------------- statistics helpers
def holm(p):
    p = np.array(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(run, 1)
    return adj
def wtl(a, b):
    d = a - b; return int((d > 1e-9).sum()), int((d.abs() <= 1e-9).sum()), int((d < -1e-9).sum())
def wp(a, b):
    # differences below 1e-12 are floating-point noise (e.g. identical predictions): treat them as ties
    d = np.round(np.asarray(a, float) - np.asarray(b, float), 12)
    return 1.0 if (d == 0).all() else wilcoxon(d).pvalue

OUTS = {}
r = (2 * bench.n_class - 2) / bench.n_feat
OUTS['bench'] = dict(frac_reduced=float((2 * bench.n_class - 2 < bench.n_feat).mean()), median_ratio=float(r.median()),
                     n_feat_median=float(bench.n_feat.median()), k_range=[int(bench.n_class.min()), int(bench.n_class.max())])

# ---- annotation strategies (stack A, tree-ensemble metas) ----
pairs = [(he, b, t) for he in ['LCPN', 'LCL'] for b in ['XGB', 'ETC', 'RF', 'LGB'] for t in ['XGB', 'ETC', 'RF', 'LGB']]
nm = lambda md, he, b, t: f'HiStack-{md}-A-{he}[{b}>{t}]'
hold = {}
for m in METRICS:
    d = A[m]; hold[m] = {md: float(np.mean([d[nm(md, *p)].mean() for p in pairs])) for md in ['oof5', 'hold', 'ins']}
    a_ = np.array([d[nm('oof5', *p)].values for p in pairs]).ravel(); b_ = np.array([d[nm('hold', *p)].values for p in pairs]).ravel()
    hold[m]['oof_beats_hold_settings'] = int(sum(d[nm('oof5', *p)].mean() > d[nm('hold', *p)].mean() for p in pairs))
    hold[m]['p_oof_vs_hold'] = float(wilcoxon(a_, b_).pvalue)
gap = pd.DataFrame({i: A['f1'][nm('oof5', *p)] - A['f1'][nm('hold', *p)] for i, p in enumerate(pairs)}).mean(axis=1)
rho = spearmanr(bench.loc[gap.index, 'n_sample'], gap); hold['spearman_gap_nsample'] = [float(rho.statistic), float(rho.pvalue)]
dd = A['raw_dur']
for md in ['oof5', 'hold', 'ins']:
    cs = [c for c in dd.columns if c.startswith(f'ann-{md}_')]; hold[f'ann_sum_{md}'] = float(dd[cs].astype(float).sum().mean())
bs = [c for c in dd.columns if c.startswith('tr_') and c.endswith('+')]; hold['base_fit_sum'] = float(dd[bs].astype(float).sum().mean())
OUTS['dev_holdout'] = hold

# ---- development grid ----
f = G['f1']; keepFC = [f'FC[{c.upper()}]' for c in FCS]
Hs = [c for c in f.columns if c.startswith('HiStack') and '-X-' not in c]
P = pd.DataFrame([re.match(r'HiStack-(ins|oof5)-(AX|A)-(LCL|LCPN)\[(\w+)>(\w+)\]', c).groups() for c in Hs],
                 columns=['mode', 'inp', 'he', 'base', 'meta'], index=Hs)
dev, factor_tables = {}, {}
for m in METRICS:
    t = G[m]
    for fac in ['mode', 'inp', 'he', 'base', 'meta']:
        Gf = pd.DataFrame({lv: t[P.index[P[fac] == lv]].mean(axis=1) for lv in sorted(P[fac].unique())})
        e = dict(mean={k: float(v) for k, v in Gf.mean().items()}, rank={k: float(v) for k, v in Gf.rank(axis=1, ascending=False).mean().items()})
        if Gf.shape[1] > 2: e['friedman_p'] = float(friedmanchisquare(*[Gf[c] for c in Gf]).pvalue)
        else: e['wilcoxon_p'] = float(wilcoxon(Gf.iloc[:, 0], Gf.iloc[:, 1]).pvalue)
        dev.setdefault(m, {})[fac] = e
        if m == 'f1': factor_tables[fac] = Gf
    a_ = [c for c in Hs if '-A-' in c]; D = np.array([t[c.replace('-A-', '-AX-')] - t[c] for c in a_]).ravel()
    dev[m]['AX_minus_A'] = [float(D.mean()), int((D > 0).sum()), int((D < 0).sum()), float(wilcoxon(D).pvalue)]
    o_ = [c for c in Hs if '-ins-' in c]; D = np.array([t[c.replace('-ins-', '-oof5-')] - t[c] for c in o_]).ravel()
    dev[m]['O_minus_I'] = [float(D.mean()), int((D > 0).sum()), int((D < 0).sum()), float(wilcoxon(D).pvalue)]
dev['base_by_mode'] = {b: {md: float(G['f1'][P.index[(P.base == b) & (P['mode'] == md)]].mean().mean()) for md in ['ins', 'oof5']} for b in ['XGB', 'ETC', 'RF', 'LGB']}
pool = [c for c in f.columns if (not c.startswith('FC[') or c in keepFC) and '-X-' not in c]
F = f[pool]; rk = F.rank(axis=1, ascending=False).mean()
fam = lambda c: 'FC' if c.startswith('FC[') else ('HS-' + c.split('-')[1] + '-' + c.split('-')[2] if c.startswith('HiStack') else ('HE+F' if '+F[' in c else 'HE+'))
tab = pd.DataFrame({'F1': F.mean(), 'ACC': G['acc'][pool].mean(), 'AUC': G['auc'][pool].mean(), 'rank': rk, 'fam': [fam(c) for c in pool]})
best = tab.loc[tab.groupby('fam')['rank'].idxmin()].sort_values('rank')
dev['n_configs'] = len(pool); dev['n_histack'] = len(Hs)
dev['best'] = {lab(c): {k: (float(v) if k != 'fam' else v) for k, v in row.items()} for c, row in best.iterrows()}
dev['ctrl_LR_X'] = {m: float(G[m]['HiStack-ins-X-LCL[XGB>LR]'].mean()) for m in METRICS}
OUTS['dev'] = dev

# ---- held-out ----
T = H
SEL = ['HiStack-ins-AX-LCL[RF>LR]', 'HiStack-ins-A-LCPN[RF>LR]', 'HiStack-oof5-AX-LCL[ETC>XGB]', 'HiStack-oof5-A-LCPN[ETC>LR]']
MAIN = SEL + ['LCPN+F[XGB]', 'LCPN+[XGB]'] + keepFC
ho = {'n': int(len(T['f1']))}
for m in METRICS + ['dur']:
    D = T[m][MAIN]
    if m != 'dur':
        ho[m] = {'mean': {lab(c): float(D[c].mean()) for c in MAIN}, 'std': {lab(c): float(D[c].std()) for c in MAIN},
                 'rank': {lab(c): float(v) for c, v in D.rank(axis=1, ascending=False).mean().items()},
                 'friedman_p': float(friedmanchisquare(*[D[c] for c in MAIN]).pvalue)}
        prs = list(itertools.combinations(MAIN, 2)); ps = [wp(D[a], D[b]) for a, b in prs]; adj = holm(ps)
        ho[m]['pairs'] = {f'{lab(a)}||{lab(b)}': [float(p), float(q)] for (a, b), p, q in zip(prs, ps, adj)}
        refs = ['LCPN+F[XGB]'] + keepFC; rows, ps = [], []
        for c in SEL:
            for r_ in refs:
                w, t_, l = wtl(D[c], D[r_]); p = wp(D[c], D[r_]); ps.append(p)
                rows.append([lab(c), lab(r_), float((D[c] - D[r_]).mean()), w, t_, l, float(p)])
        ho[m]['mcm'] = [r_ + [float(q)] for r_, q in zip(rows, holm(ps))]
    else:
        ho['dur'] = {'median': {lab(c): float(D[c].median()) for c in MAIN},
                     'ratio_vs_xgb_median': {lab(c): float((D[c] / D['FC[XGB]']).median()) for c in MAIN}}
AB = [('AX_vs_X', 'HiStack-ins-AX-LCL[RF>LR]', 'HiStack-ins-X-LCL[RF>LR]'), ('A_vs_X', 'HiStack-ins-A-LCL[RF>LR]', 'HiStack-ins-X-LCL[RF>LR]'),
      ('HS_vs_HEplus', 'HiStack-ins-AX-LCL[RF>LR]', 'LCL+[RF]'), ('HS_vs_HEF', 'HiStack-ins-AX-LCL[RF>LR]', 'LCL+F[RF]'),
      ('HSO_vs_HEplus', 'HiStack-oof5-A-LCPN[ETC>LR]', 'LCPN+[ETC]'),
      ('AX_vs_A_LCLRF_I', 'HiStack-ins-AX-LCL[RF>LR]', 'HiStack-ins-A-LCL[RF>LR]'), ('AX_vs_A_LCPNRF_I', 'HiStack-ins-AX-LCPN[RF>LR]', 'HiStack-ins-A-LCPN[RF>LR]'),
      ('AX_vs_A_LCLETC_O', 'HiStack-oof5-AX-LCL[ETC>XGB]', 'HiStack-oof5-A-LCL[ETC>XGB]'), ('AX_vs_A_LCPNETC_O', 'HiStack-oof5-AX-LCPN[ETC>LR]', 'HiStack-oof5-A-LCPN[ETC>LR]'),
      ('I_vs_O_LCLRF_AX', 'HiStack-ins-AX-LCL[RF>LR]', 'HiStack-oof5-AX-LCL[RF>LR]'), ('I_vs_O_LCLETC_AX', 'HiStack-ins-AX-LCL[ETC>XGB]', 'HiStack-oof5-AX-LCL[ETC>XGB]')]
ho['ablation'] = {}
for n, a, b in AB:
    ho['ablation'][n] = {'a': lab(a), 'b': lab(b)}
    for m in METRICS:
        w, t_, l = wtl(T[m][a], T[m][b]); ho['ablation'][n][m] = [float((T[m][a] - T[m][b]).mean()), w, t_, l, float(wp(T[m][a], T[m][b]))]
ho['ctrl_LR_X'] = {m: float(T[m]['HiStack-ins-X-LCL[RF>LR]'].mean()) for m in METRICS}
g = T['f1']['HiStack-ins-AX-LCL[RF>LR]'] - T['f1']['FC[XGB]']; b = bench.loc[g.index]
ho['gain_corr'] = {v: [float(spearmanr(b[c], g).statistic), float(spearmanr(b[c], g).pvalue)] for v, c in [('k', 'n_class'), ('m', 'n_sample'), ('n', 'n_feat')]}
ho['gain_top'] = [(str(b.loc[i, 'short']), float(g[i])) for i in g.sort_values(ascending=False).index[:5]]
ho['gain_bottom'] = [(str(b.loc[i, 'short']), float(g[i])) for i in g.sort_values().index[:3]]
OUTS['heldout'] = ho
json.dump(OUTS, open(os.path.join(OUT, 'stats.json'), 'w'), indent=1, ensure_ascii=False)

# --------------------------------------------------------------------------- figures
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#444444','ytick.color':'#444444','pdf.fonttype':42})
BLUE,ORANGE,AQUA,GRAY,INK,INK2='#257de0','#f47230','#00b894','#9a9a9a','#191919','#666666'
def cliques(D, alpha=0.05):
    cols=list(D.columns); prs=list(itertools.combinations(cols,2))
    ps=[(1.0 if ((D[a]-D[b]).abs()<1e-12).all() else wilcoxon(D[a],D[b]).pvalue) for a,b in prs]; adj=holm(ps)
    sig={frozenset(p):q<alpha for p,q in zip(prs,adj)}
    rk=D.rank(axis=1,ascending=False).mean().sort_values(); order=list(rk.index)
    out=[]
    for i in range(len(order)):
        j=i
        while j+1<len(order) and all(not sig[frozenset((order[a],order[j+1]))] for a in range(i,j+1)): j+=1
        if j>i and not any(s<=i and e>=j for s,e in out): out.append((i,j))
    return rk, out
def draw_cdd(ax, D, labels, title, hl=()):
    rk,cl=cliques(D); n=len(rk); lo,hi=int(np.floor(rk.min())),int(np.ceil(rk.max()))
    lo=max(1,lo); hi=max(hi,lo+2)
    ax.set_xlim(-0.5,1.5); ax.set_ylim(0,1); ax.axis('off')
    y0=0.80
    def xp(r): return (hi-r)/(hi-lo)  # best (rank 1) on the right
    ax.plot([0,1],[y0,y0],color=INK,lw=0.8)
    for t in range(lo,hi+1):
        ax.plot([xp(t)]*2,[y0,y0+0.025],color=INK,lw=0.8); ax.text(xp(t),y0+0.04,str(t),ha='center',va='bottom',fontsize=7,color=INK2)
    ax.text(0.5,0.99,title,ha='center',va='bottom',fontsize=9,fontweight='bold',color=INK)
    order=list(rk.index); half=int(np.ceil(n/2)); best=order[:half]; worst=order[half:]
    step=0.62/ max(half,1)
    for i,c in enumerate(best):
        y=y0-0.12-i*step; x=xp(rk[c]); col=BLUE if c in hl else INK
        ax.plot([x,x],[y0,y],color=INK2,lw=0.6); ax.plot([x,1.04],[y,y],color=INK2,lw=0.6)
        ax.text(1.06,y,f'{rk[c]:.2f}  {labels[c]}',ha='left',va='center',fontsize=7,color=col)
    for i,c in enumerate(reversed(worst)):
        y=y0-0.12-i*step; x=xp(rk[c]); col=BLUE if c in hl else INK
        ax.plot([x,x],[y0,y],color=INK2,lw=0.6); ax.plot([-0.04,x],[y,y],color=INK2,lw=0.6)
        ax.text(-0.06,y,f'{labels[c]}  {rk[c]:.2f}',ha='right',va='center',fontsize=7,color=col)
    for k,(i,j) in enumerate(cl):
        y=y0-0.035-k*0.025; ax.plot([xp(rk[order[i]])+0.012,xp(rk[order[j]])-0.012],[y,y],color=INK,lw=2.0,solid_capstyle='round')
T=H; S=OUTS; FIG=os.path.join(OUT,'fig'); os.makedirs(FIG,exist_ok=True)
# ---- Fig: held-out CDDs ----
fig,axs=plt.subplots(3,1,figsize=(7.2,6.0))
for ax,m,t in zip(axs,['f1','acc','auc'],['(a) Macro F1','(b) Accuracy','(c) AUC']):
    draw_cdd(ax,T[m][MAIN],{c:lab(c) for c in MAIN},t,hl=SEL)
plt.subplots_adjust(left=0.22,right=0.78,hspace=0.12,top=0.98,bottom=0.0)
fig.savefig(os.path.join(FIG,'fig_cdd_heldout.pdf')); fig.savefig(os.path.join(FIG,'fig_cdd_heldout.png'),dpi=150); plt.close(fig)
# ---- Fig: dev20 factor CDDs (F1) ----
fig,axs=plt.subplots(3,1,figsize=(7.2,4.4))
names={'mode':{},'base':{},'meta':{}}
f=G['f1']
HH=[c for c in f.columns if c.startswith('HiStack') and '-X-' not in c]
MI=pd.DataFrame({f"{'I' if md=='ins' else 'O'}-{inp}": f[[c for c in HH if f'-{md}-{inp}-' in c]].mean(axis=1) for md in ['ins','oof5'] for inp in ['A','AX']})
for ax,(G,t) in zip(axs,[(MI,'(a) Annotation strategy × stack input'),(factor_tables['base'],'(b) Base classifier of the hierarchy'),(factor_tables['meta'],'(c) Meta-classifier')]):
    draw_cdd(ax,G,{c:c for c in G.columns},t)
plt.subplots_adjust(left=0.2,right=0.8,hspace=0.15,top=0.95,bottom=0.0)
fig.savefig(os.path.join(FIG,'fig_cdd_dev_factors.pdf')); fig.savefig(os.path.join(FIG,'fig_cdd_dev_factors.png'),dpi=150); plt.close(fig)
# ---- Fig: annotation strategy on dev (A-only run, incl. holdout) ----
h=S['dev_holdout']; fig,axs=plt.subplots(1,3,figsize=(7.2,1.9))
modes=[('ins','In-sample (I)',GRAY),('hold','Holdout',ORANGE),('oof5','5-fold OOF (O)',BLUE)]
for ax,m,t in zip(axs,['f1','acc','auc'],['Macro F1','Accuracy','AUC']):
    for i,(md,nm,col) in enumerate(modes):
        v=h[m][md]; ax.scatter(v,2-i,s=40,color=col,zorder=3,edgecolor='white',linewidth=0.8)
        ax.text(v,2-i+0.28,f'{v:.3f}',ha='center',va='bottom',fontsize=6.5,color=INK2)
    lo=min(h[m][md] for md,_,_ in modes); hi=max(h[m][md] for md,_,_ in modes); pad=(hi-lo)*0.35
    ax.set_xlim(lo-pad,hi+pad); ax.set_ylim(-0.6,2.9); ax.set_yticks([2,1,0]); ax.set_yticklabels([nm for _,nm,_ in modes] if m=='f1' else ['','',''])
    ax.set_title(t,fontsize=9,loc='left'); ax.xaxis.grid(True,color='#eeeeee',lw=0.6); ax.tick_params(axis='y',length=0)
    ax.spines['left'].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG,'fig_dev_annotation.pdf')); fig.savefig(os.path.join(FIG,'fig_dev_annotation.png'),dpi=150); plt.close(fig)
# ---- Fig: per-dataset HS-I-AX vs XGB ----
a=T['f1']['HiStack-ins-AX-LCL[RF>LR]']; b=T['f1']['FC[XGB]']; g=a-b
fig,axs=plt.subplots(1,2,figsize=(7.2,3.0))
ax=axs[0]; win=g>1e-9
ax.plot([0,1],[0,1],color=GRAY,lw=0.8,zorder=1)
ax.scatter(b[win],a[win],s=16,color=BLUE,edgecolor='white',linewidth=0.6,zorder=3,label=f'HiStack better ({int(win.sum())})')
ax.scatter(b[~win],a[~win],s=16,color=ORANGE,edgecolor='white',linewidth=0.6,zorder=3,label=f'XGB better ({int((~win).sum())})')
ax.set_xlabel('XGB (flat) macro F1'); ax.set_ylabel('HS-I-AX: LCL[RF]→LR macro F1'); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_aspect('equal')
ax.legend(frameon=False,fontsize=7,loc='upper left'); ax.set_title('(a) Per-dataset macro F1',fontsize=9,loc='left')
ax=axs[1]; nf=bench.loc[g.index,'n_feat']
ax.axhline(0,color=GRAY,lw=0.8)
ax.scatter(nf,g,s=16,color=np.where(win,BLUE,ORANGE),edgecolor='white',linewidth=0.6,zorder=3)
ax.set_xscale('log'); ax.set_xlabel('Number of features n (log scale)'); ax.set_ylabel('Δ macro F1 (HiStack − XGB)')
rho=S['heldout']['gain_corr']['n']; ax.set_title('(b) Gain vs. dimensionality',fontsize=9,loc='left'); ax.text(0.02,0.04,f'Spearman ρ = {rho[0]:.2f}, p = {rho[1]:.2f}',transform=ax.transAxes,fontsize=7,color=INK2)
ax.yaxis.grid(True,color='#eeeeee',lw=0.6)
fig.tight_layout(); fig.savefig(os.path.join(FIG,'fig_perdataset.pdf')); fig.savefig(os.path.join(FIG,'fig_perdataset.png'),dpi=150); plt.close(fig)
# ---- Fig: runtime vs F1 ----
fig,ax=plt.subplots(figsize=(4.8,3.0))
for c in MAIN:
    rt=T['dur'][c].median(); fv=T['f1'][c].mean()
    col=BLUE if c in SEL else (AQUA if c.startswith('LCPN') else INK2)
    ax.scatter(rt,fv,s=28,color=col,edgecolor='white',linewidth=0.8,zorder=3)
    l=lab(c); dx,ha=(1.12,'left')
    if l in ('HS-O-AX: LCL[ETC]→XGB','HS-O-A: LCPN[ETC]→LR','LCPN+F[XGB]'): dx,ha=(0.89,'right')
    ax.text(rt*dx,fv,l,fontsize=6.5,va='center',ha=ha,color=INK)
ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator([0.2,0.5,1,2,5])); ax.xaxis.set_major_formatter(FixedFormatter(['0.2','0.5','1','2','5'])); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xlabel('Median total runtime per dataset (s, log scale)'); ax.set_ylabel('Mean macro F1 (held-out)')
ax.yaxis.grid(True,color='#eeeeee',lw=0.6); ax.set_xlim(0.12,8)
fig.tight_layout(); fig.savefig(os.path.join(FIG,'fig_runtime.pdf')); fig.savefig(os.path.join(FIG,'fig_runtime.png'),dpi=150); plt.close(fig)
print('wrote', OUT)
