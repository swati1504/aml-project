"""Final Project Part 2: improved clinical-trial outcome model.

Builds on the midterm pipeline (midterm_lib.py, verbatim midterm code) and adds:
  1. Frozen pretrained sentence embeddings of the eligibility criteria (inclusion / exclusion pooled separately,
     as in HINT), diseases and drugs  (part2_embed.py)  -> blocks  E_<tag>, Epca_<tag>, eknn_<tag>.
  2. Stopping-reason supervision used ONLY as a training target (never an input):
       * a two-part ("hurdle") decomposition  P(success) = (1 - P(stopped)) * P(success | not stopped);
       * a multi-task PyTorch MLP with auxiliary stopped / stopping-reason heads.
  3. A larger stacked ensemble (logistic meta-learner with per-phase intercepts and a per-phase start-year trend).

Every split is (fit, app): features and models are fit on `fit` only and applied to `app`.
Label-derived features (hist, tani, clrate, eknn) are out-of-fold on `fit`, grouped by trial_id.
"""
import os, time, pickle, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, f1_score

import midterm_lib as M
from midterm_lib import PHASES, REASONS, parse, dense, per_phase, lr_pooled, hgb, HGB_KW, logit, summarize, phase_table

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get('P2_DATA_DIR', os.path.join(HERE, '..', 'data'))
CACHE = os.path.join(DATA_DIR, 'cache')
os.makedirs(CACHE, exist_ok=True)
EMB_PARTS = ('inc', 'exc', 'dis', 'drug')


# ============================================================================ data
def load_data():
    """Parsed train / val / test. Adds `stopped` and r_<reason> (training targets only) from the stopping-reason
    files when present; trials without a recorded stopping reason get stopped = 0."""
    tr, va, te = [parse(pd.read_csv(os.path.join(DATA_DIR, f'outcome_{s}.csv'))) for s in ('train', 'val', 'test')]
    parts = [pd.read_csv(os.path.join(DATA_DIR, f'stopping_reason_{s}.csv')) for s in ('train', 'val')
             if os.path.exists(os.path.join(DATA_DIR, f'stopping_reason_{s}.csv'))]
    stop = pd.concat(parts).set_index('ID') if parts else pd.DataFrame(columns=REASONS)
    for d in (tr, va, te):
        d['stopped'] = d.ID.isin(stop.index).astype(int)
        for r in REASONS:
            d['r_' + r] = d.ID.map(stop[r]).fillna(0).astype(int) if len(stop) else 0
    te['stopped'] = 0                      # unknown for test; never used
    return tr, va, te


_EMB = {}
def emb(df, tag):
    """Frozen sentence embeddings for the rows of df (looked up by ID)."""
    if tag not in _EMB:
        z = np.load(os.path.join(CACHE, f'emb_{tag}.npz'), allow_pickle=True)
        idx = pd.Series(np.arange(len(z['ID'])), index=z['ID'])
        _EMB[tag] = (idx, {k: z[k] for k in EMB_PARTS})
    idx, Z = _EMB[tag]
    i = idx.loc[df.ID.values].values
    return {k: Z[k][i] for k in EMB_PARTS}


# ============================================================================ new feature blocks
def emb_knn(Zf, y_f, ph_f, Za, k=25):
    """Similar-trial outcome feature: for each app trial, the similarity-weighted phase-residual outcome of its k most
    similar fit trials (cosine on frozen embeddings), the top similarity and the mean top-k similarity."""
    pm = pd.Series(y_f).groupby(ph_f).mean()
    r = y_f - pd.Series(ph_f).map(pm).values
    out = np.zeros((len(Za), 3), np.float32)
    for s in range(0, len(Za), 2048):
        S = Za[s:s + 2048] @ Zf.T
        idx = np.argpartition(-S, k, 1)[:, :k]
        sv = np.take_along_axis(S, idx, 1).clip(0)
        out[s:s + 2048, 0] = (sv * r[idx]).sum(1) / np.maximum(sv.sum(1), 1e-6)
        out[s:s + 2048, 1] = sv.max(1)
        out[s:s + 2048, 2] = sv.mean(1)
    return out


def add_emb_blocks(Bf, Ba, fit, app, tag, n_pca=16, k=25):
    fit = fit.reset_index(drop=True); app = app.reset_index(drop=True)
    Ef, Ea = emb(fit, tag), emb(app, tag)
    Bf[f'E_{tag}'] = np.hstack([Ef[p] for p in EMB_PARTS]); Ba[f'E_{tag}'] = np.hstack([Ea[p] for p in EMB_PARTS])
    # per-part PCA (fit on the fit split only) -> compact inputs for tree models
    pf, pa = [], []
    for p in EMB_PARTS:
        pca = PCA(n_pca, random_state=0).fit(Ef[p]); pf.append(pca.transform(Ef[p])); pa.append(pca.transform(Ea[p]))
    Bf[f'Epca_{tag}'], Ba[f'Epca_{tag}'] = np.hstack(pf), np.hstack(pa)
    # similar-trial outcome features in two spaces: criteria (inc+exc) and indication+intervention (disease+drug)
    spaces = [('inc', 'exc'), ('dis', 'drug')]
    Zf = [normalize(np.hstack([Ef[a], Ef[b]])) for a, b in spaces]
    Za = [normalize(np.hstack([Ea[a], Ea[b]])) for a, b in spaces]
    y, ph = fit.label.values.astype(float), fit.phase.values
    kf = np.zeros((len(fit), 3 * len(spaces)), np.float32)
    for a, b in GroupKFold(5).split(fit, groups=fit.trial_id):
        kf[b] = np.hstack([emb_knn(z[a], y[a], ph[a], z[b], k) for z in Zf])
    Bf[f'eknn_{tag}'] = kf
    Ba[f'eknn_{tag}'] = np.hstack([emb_knn(zf, y, ph, za, k) for zf, za in zip(Zf, Za)])


TAGS = ('minilm', 'pubmedbert')


def build_blocks2(fit, app, tags=TAGS):
    t0 = time.time()
    Bf, Ba = M.build_blocks(fit, app)
    for tag in tags:
        if os.path.exists(os.path.join(CACHE, f'emb_{tag}.npz')):
            add_emb_blocks(Bf, Ba, fit, app, tag)
    Bf['_t'] = time.time() - t0
    return Bf, Ba


# ============================================================================ splits
def make_splits(train, val, test, which=('dev',)):
    """dev  : val (fit train -> val) + cv0..4 (grouped 5-fold on train)   -> model selection, stacker training
       final: test (fit train+val -> test) + fcv0..4 (grouped 5-fold on train+val)
       th   : temporal holdout: fit train+val with start_year <= 2009 -> 2010-2013, + thcv0..4 inside the fit part"""
    S = {}
    tv = pd.concat([train, val], ignore_index=True)
    def folds(df, pre):
        for i, (a, b) in enumerate(GroupKFold(5).split(df, groups=df.trial_id)):
            S[f'{pre}{i}'] = (df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True))
    if 'dev' in which:
        S['val'] = (train.reset_index(drop=True), val.reset_index(drop=True)); folds(train, 'cv')
    if 'final' in which:
        S['test'] = (tv, test.reset_index(drop=True)); folds(tv, 'fcv')
    if 'th' in which:
        old, new = tv[tv.year <= 2009].reset_index(drop=True), tv[tv.year >= 2010].reset_index(drop=True)
        S['th'] = (old, new); folds(old, 'thcv')
    return S


# ============================================================================ base learners: f(Bf, fit, Ba, app) -> p(app)
D_MID = M.D_ALL + ['svd']                                    # midterm HGB inputs
D_NEW = lambda tag: D_MID + [f'Epca_{tag}', f'eknn_{tag}']    # + embedding PCA + similar-trial outcome


def _hgb_target(blocks, target='label', subset=None, **kw):
    """HGB on an arbitrary training target / subset of the fit rows (used by the two-part model)."""
    def f(Bf, fit, Ba, app):
        X, Xa = dense(Bf, blocks), dense(Ba, blocks)
        m = np.ones(len(fit), bool) if subset is None else subset(fit).values
        clf = HistGradientBoostingClassifier(**{**HGB_KW, **kw}).fit(X[m], fit[target].values[m])
        return clf.predict_proba(Xa)[:, 1]
    return f


def hurdle_parts(blocks, **kw):
    """Two-part model. Returns a dict of the stop model and the completed-trial model."""
    return {'stop': _hgb_target(blocks, 'stopped', **kw),
            'comp': _hgb_target(blocks, 'label', subset=lambda d: d.stopped == 0, **kw)}


def _lr_target(target='label', subset=None, C=0.3, tag=None, alpha=0.5,
               dense_blocks=('phase', 'design', 'hist', 'tani', 'desc')):
    """Pooled LR (TF-IDF + standardised dense [+ alpha * embeddings]) on an arbitrary target / subset of fit rows."""
    def f(Bf, fit, Ba, app):
        blocks = list(dense_blocks) + ([f'eknn_{tag}'] if tag else [])
        sc = StandardScaler().fit(dense(Bf, blocks))
        def X(B):
            parts = [B['tfidf'], sp.csr_matrix(sc.transform(dense(B, blocks)))]
            if tag:
                parts.append(sp.csr_matrix(alpha * B[f'E_{tag}']))
            return sp.hstack(parts).tocsr()
        m = np.ones(len(fit), bool) if subset is None else subset(fit).values
        Xf = X(Bf)
        return LogisticRegression(C=C, max_iter=5000).fit(Xf[m], fit[target].values[m]).predict_proba(X(Ba))[:, 1]
    return f


def hurdle_lr(tag=None, C=0.3, alpha=0.5):
    """Two-part model with pooled LR components (text-driven, complements the HGB version)."""
    return {'stop': _lr_target('stopped', C=C, tag=tag, alpha=alpha),
            'comp': _lr_target('label', subset=lambda d: d.stopped == 0, C=C, tag=tag, alpha=alpha)}


def catboost(blocks, target='label', subset=None, **kw):
    def f(Bf, fit, Ba, app):
        from catboost import CatBoostClassifier
        P = dict(iterations=800, learning_rate=0.03, depth=6, l2_leaf_reg=5, rsm=0.5, random_seed=0, verbose=0,
                 thread_count=4, allow_writing_files=False)
        P.update(kw)
        m = np.ones(len(fit), bool) if subset is None else subset(fit).values
        clf = CatBoostClassifier(**P).fit(dense(Bf, blocks)[m], fit[target].values[m])
        return clf.predict_proba(dense(Ba, blocks))[:, 1]
    return f


def hurdle_cb(blocks, **kw):
    """Two-part model with CatBoost components."""
    return {'stop': catboost(blocks, 'stopped', **kw),
            'comp': catboost(blocks, 'label', subset=lambda d: d.stopped == 0, **kw)}


def lr_emb(tag, C=0.3, alpha=1.0, with_tfidf=True, extra=('phase', 'design', 'hist', 'tani', 'desc')):
    """Pooled LR on [TF-IDF] + frozen embeddings + standardised dense blocks + phase one-hot.
    The embedding block is NOT standardised (that gives ~1.5-3k unit-variance dims and overfits badly); it enters as
    the raw unit-norm vectors times alpha, so alpha sets its regularisation relative to the TF-IDF block."""
    def f(Bf, fit, Ba, app):
        blocks = list(extra) + [f'eknn_{tag}']
        sc = StandardScaler().fit(dense(Bf, blocks))
        def X(B):
            parts = ([B['tfidf']] if with_tfidf else []) + [sp.csr_matrix(alpha * B[f'E_{tag}']),
                                                             sp.csr_matrix(sc.transform(dense(B, blocks)))]
            return sp.hstack(parts).tocsr()
        return LogisticRegression(C=C, max_iter=5000).fit(X(Bf), fit.label.values).predict_proba(X(Ba))[:, 1]
    return f


# ---------------------------------------------------------------------------- PyTorch multi-task MLP
def mlp(tag, mode='mt', aux=1.0, epochs=20, seeds=3, hidden=256, h2=64, drop=0.3, in_drop=0.1, lr=1e-3, wd=1e-2,
        dense_blocks=('phase', 'design', 'hist', 'tani', 'desc', 'act')):
    """MLP on [frozen embeddings, standardised dense features].
    mode='single': BCE on success only.
    mode='mt'    : + auxiliary heads for `stopped` and the 5 stopping reasons (reasons masked to stopped trials).
    mode='hurdle': success probability factorised as sigmoid(c) * (1 - sigmoid(s)); c is also trained on
                   completed trials only, s on `stopped`.  aux weights the auxiliary losses."""
    def f(Bf, fit, Ba, app):
        import torch, torch.nn as nn, torch.nn.functional as F
        torch.set_num_threads(4)
        D, Da = dense(Bf, list(dense_blocks) + [f'eknn_{tag}']), dense(Ba, list(dense_blocks) + [f'eknn_{tag}'])
        sc = StandardScaler().fit(D)
        X = np.hstack([Bf[f'E_{tag}'], np.clip(sc.transform(D), -5, 5)]).astype(np.float32)
        Xa = np.hstack([Ba[f'E_{tag}'], np.clip(sc.transform(Da), -5, 5)]).astype(np.float32)
        y = fit.label.values.astype(np.float32); s = fit.stopped.values.astype(np.float32)
        R = fit[['r_' + r for r in REASONS]].values.astype(np.float32)
        Xt, yt, st, Rt, Xat = map(torch.from_numpy, (X, y, s, R, Xa))
        preds = []
        for seed in range(seeds):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            net = nn.Sequential(nn.Dropout(in_drop), nn.Linear(X.shape[1], hidden), nn.GELU(), nn.Dropout(drop),
                                nn.Linear(hidden, h2), nn.GELU(), nn.Dropout(drop), nn.Linear(h2, 2 + len(REASONS)))
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            for ep in range(epochs):
                net.train()
                for b in np.array_split(rng.permutation(len(X)), max(1, len(X) // 128)):
                    b = torch.from_numpy(b)
                    o = net(Xt[b]); yb, sb, Rb = yt[b], st[b], Rt[b]
                    if mode == 'hurdle':
                        lp = F.logsigmoid(o[:, 0]) + F.logsigmoid(-o[:, 1])              # log p(success)
                        l1m = torch.log1p(-lp.exp().clamp(max=1 - 1e-6))                  # log p(fail)
                        loss = -(yb * lp + (1 - yb) * l1m).mean()
                        comp = sb == 0
                        aux_l = F.binary_cross_entropy_with_logits(o[:, 1], sb)
                        if comp.any():
                            aux_l = aux_l + F.binary_cross_entropy_with_logits(o[comp, 0], yb[comp])
                    else:
                        loss = F.binary_cross_entropy_with_logits(o[:, 0], yb)
                        aux_l = F.binary_cross_entropy_with_logits(o[:, 1], sb)
                    if mode != 'single':
                        st_m = sb > 0
                        if st_m.any():
                            aux_l = aux_l + F.binary_cross_entropy_with_logits(o[st_m, 2:], Rb[st_m])
                        loss = loss + aux * aux_l
                    opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                o = net(Xat)
                p = (torch.sigmoid(o[:, 0]) * torch.sigmoid(-o[:, 1])) if mode == 'hurdle' else torch.sigmoid(o[:, 0])
            preds.append(p.numpy().astype(float))
        return np.mean(preds, 0)
    return f


# ============================================================================ runner with prediction cache
def _group(split):
    """Prediction-cache file a split belongs to: dev (val, cv*), final (test, fcv*), th (th, thcv*).
    One file per group, so runs of different groups can execute concurrently without overwriting each other."""
    return 'final' if split == 'test' or split.startswith('fcv') else 'th' if split.startswith('th') else 'dev'


def _pred_file(group):
    return os.path.join(CACHE, f'p2_preds_{group}.pkl')


def load_preds():
    P = {}
    for g in ('dev', 'final', 'th'):
        if os.path.exists(_pred_file(g)):
            P.update(pickle.load(open(_pred_file(g), 'rb')))
    return P


def save_preds(P, groups=('dev', 'final', 'th')):
    for g in groups:
        part = {k: v for k, v in P.items() if _group(k[1]) == g}
        if part:
            pickle.dump(part, open(_pred_file(g) + '.tmp', 'wb')); os.replace(_pred_file(g) + '.tmp', _pred_file(g))


def run(models, splits, P=None, force=(), verbose=True):
    """models: {name: fn or dict-of-fns (multi-output, stored as name/key)}. Builds blocks one split at a time
    (memory) and caches every prediction in P[(name, split)]."""
    P = load_preds() if P is None else P
    def todo(split):
        out = []
        for n, f in models.items():
            keys = [f'{n}/{k}' for k in f] if isinstance(f, dict) else [n]
            if n in force or any((k, split) not in P for k in keys):
                out.append(n)
        return out
    for split, (fit, app) in splits.items():
        names = todo(split)
        if not names:
            continue
        t0 = time.time()
        Bf, Ba = build_blocks2(fit, app)
        tb = time.time() - t0
        for n in names:
            t1 = time.time(); f = models[n]
            try:
                if isinstance(f, dict):
                    for k, g in f.items():
                        P[(f'{n}/{k}', split)] = g(Bf, fit, Ba, app)
                else:
                    P[(n, split)] = f(Bf, fit, Ba, app)
            except KeyError as e:                       # a block is missing (embeddings not computed yet): skip
                if verbose:
                    print(f'  [{split}] {n}: skipped, missing block {e}', flush=True)
                continue
            if verbose:
                print(f'  [{split}] {n}: {time.time() - t1:.0f}s', flush=True)
        save_preds(P, groups=(_group(split),))
        if verbose:
            print(f'[{split}] blocks {tb:.0f}s, models {time.time() - t0 - tb:.0f}s', flush=True)
        del Bf, Ba
    return P


def derived(P, name, fn, parts, splits):
    """Store a prediction computed from other cached predictions (e.g. the two-part product)."""
    for s in splits:
        if all((p, s) in P for p in parts):
            P[(name, s)] = fn(*[P[(p, s)] for p in parts])
    return P


def oof(P, name, train, pre='cv'):
    """Out-of-fold prediction over the 5 grouped folds, re-assembled in the original row order."""
    o = np.zeros(len(train))
    for i, (a, b) in enumerate(GroupKFold(5).split(train, groups=train.trial_id)):
        o[b] = P[(name, f'{pre}{i}')]
    return o


# ============================================================================ evaluation
def mean_metrics(df, p, t=0.5):
    tab = phase_table(df, p, t)
    return tab[['F1', 'ROC_AUC', 'PR_AUC', 'LogLoss']].mean().to_dict(), tab


def report(P, names, train, val, pre='cv'):
    rows = []
    for n in names:
        s, _ = mean_metrics(val, P[(n, 'val')])
        cv_auc, cv_ll = [], []
        if all((n, f'{pre}{i}') in P for i in range(5)):
            for i, (a, b) in enumerate(GroupKFold(5).split(train, groups=train.trial_id)):
                sc, _ = mean_metrics(train.iloc[b], P[(n, f'{pre}{i}')]); cv_auc.append(sc['ROC_AUC']); cv_ll.append(sc['LogLoss'])
        rows.append(dict(model=n, val_F1=s['F1'], val_AUC=s['ROC_AUC'], val_PR=s['PR_AUC'], val_LL=s['LogLoss'],
                         cv_AUC=np.mean(cv_auc) if cv_auc else np.nan, cv_AUC_sd=np.std(cv_auc) if cv_auc else np.nan,
                         cv_LL=np.mean(cv_ll) if cv_ll else np.nan))
    return pd.DataFrame(rows).round(4)


# ---------------------------------------------------------------------------- stacker (generalises the midterm's)
def meta_X(Pd, df, keys, year=True, cap=None, center=2006.0):
    ph = pd.get_dummies(df.phase).reindex(columns=PHASES, fill_value=0).astype(float).values
    cols = [logit(Pd[k]) for k in keys] + [ph[:, i] for i in range(3)]
    if year:
        yr = df.year.values.astype(float)
        if cap is not None:
            yr = np.minimum(yr, cap)
        yr = (yr - center) / 5
        cols += [ph[:, i] * yr for i in range(3)]
    return np.column_stack(cols)


class _NNLogit:
    """Logistic regression whose first n_pos coefficients are constrained >= 0 (base-model weights), the rest free
    (phase intercepts, year slopes); L2 penalty 1/(2C) on all, as in sklearn. Breiman-style non-negative stacking."""
    def __init__(self, n_pos, C=1.0):
        self.n_pos, self.C = n_pos, C

    def fit(self, X, y):
        from scipy.optimize import minimize
        y = np.asarray(y, float)
        def f(w):
            z = X @ w
            loss = np.sum(np.logaddexp(0, z) - y * z) + 0.5 / self.C * w @ w
            g = X.T @ (1 / (1 + np.exp(-z)) - y) + w / self.C
            return loss, g
        bounds = [(0, None)] * self.n_pos + [(None, None)] * (X.shape[1] - self.n_pos)
        w0 = np.r_[np.full(self.n_pos, 1.0 / max(self.n_pos, 1)), np.zeros(X.shape[1] - self.n_pos)]
        self.coef_ = minimize(f, w0, jac=True, method='L-BFGS-B', bounds=bounds).x[None, :]
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-(X @ self.coef_[0])))
        return np.column_stack([1 - p, p])


class Stacker:
    """Logistic meta-learner on logits of base predictions + per-phase intercepts (+ per-phase year trend).
    keys may include 'x/stop' (enters as logit(1 - p_stop)) so the two-part model is combined by the stacker.
    nonneg=True constrains the base-model weights to be >= 0 (intercepts / year slopes stay free)."""
    def __init__(self, keys, year=True, cap=None, C=1.0, nonneg=False):
        self.keys, self.year, self.cap, self.C, self.nonneg = keys, year, cap, C, nonneg

    def _P(self, Pd):
        return {k: (1 - Pd[k]) if k.endswith('/stop') else Pd[k] for k in self.keys}

    def fit(self, Pd, df):
        X = meta_X(self._P(Pd), df, self.keys, self.year)
        if self.nonneg:
            self.m = _NNLogit(len(self.keys), self.C).fit(X, df.label.values)
        else:
            self.m = LogisticRegression(C=self.C, max_iter=5000, fit_intercept=False).fit(X, df.label.values)
        return self

    def predict(self, Pd, df, cap='default'):
        return self.m.predict_proba(meta_X(self._P(Pd), df, self.keys, self.year,
                                           self.cap if cap == 'default' else cap))[:, 1]

    def coef(self):
        names = list(self.keys) + [f'int_{p}' for p in PHASES] + ([f'year_{p}' for p in PHASES] if self.year else [])
        return dict(zip(names, self.m.coef_[0].round(3)))


def stack_val(P, keys, train, val, year=True, C=1.0, pre='cv', app='val', nonneg=False):
    """Fit the stacker on out-of-fold train predictions, predict the app split."""
    st = Stacker(keys, year, C=C, nonneg=nonneg).fit({k: oof(P, k, train, pre) for k in keys}, train)
    return st, st.predict({k: P[(k, app)] for k in keys}, val)


def stack_crossfit(P, keys, train, year=True, C=1.0, pre='cv', nonneg=False):
    """Cross-fitted CV of the stack: stacker fit on 4 folds of OOF base predictions, scored on the 5th."""
    O = {k: oof(P, k, train, pre) for k in keys}
    out = np.zeros(len(train))
    for a, b in GroupKFold(5).split(train, groups=train.trial_id):
        st = Stacker(keys, year, C=C, nonneg=nonneg).fit({k: v[a] for k, v in O.items()}, train.iloc[a])
        out[b] = st.predict({k: v[b] for k, v in O.items()}, train.iloc[b])
    return out


def fold_scores(train, p):
    rows = []
    for a, b in GroupKFold(5).split(train, groups=train.trial_id):
        s, _ = mean_metrics(train.iloc[b], p[b]); rows.append(s)
    return pd.DataFrame(rows)


def paired_bootstrap(df, p_new, p_old, B=1000, seed=0):
    """Paired bootstrap of (new - old) mean-over-phases metrics, resampling within each phase."""
    rng = np.random.default_rng(seed)
    idx = {ph: np.where(df.phase.values == ph)[0] for ph in PHASES}
    y = df.label.values
    def m(p, ii):
        out = []
        for ph in PHASES:
            i = ii[ph]; yy, pp = y[i], np.clip(p[i], 1e-6, 1 - 1e-6)
            out.append([roc_auc_score(yy, pp), log_loss(yy, pp, labels=[0, 1]), f1_score(yy, pp >= .5),
                        average_precision_score(yy, pp)])
        return np.mean(out, 0)
    D = []
    for _ in range(B):
        ii = {ph: rng.choice(v, len(v)) for ph, v in idx.items()}
        D.append(m(p_new, ii) - m(p_old, ii))
    D = np.array(D)
    return pd.DataFrame({'metric': ['ROC_AUC', 'LogLoss', 'F1', 'PR_AUC'], 'mean_diff': D.mean(0),
                         'ci_lo': np.percentile(D, 2.5, 0), 'ci_hi': np.percentile(D, 97.5, 0),
                         'p_new_better': [(D[:, 0] > 0).mean(), (D[:, 1] < 0).mean(), (D[:, 2] > 0).mean(), (D[:, 3] > 0).mean()]})
