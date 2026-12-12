"""Midterm Part 2 feature + model code, copied VERBATIM from midterm/part2.ipynb via
final/part1_step0_reproduce_midterm.ipynb (cells 3, 5, 6, 10). Do not edit: the Final Part 2 baseline must
reproduce the midterm model exactly. New Final Part 2 code lives in p2lib.py."""
import time
SEED = 0
import ast, re, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, log_loss

warnings.filterwarnings('ignore')
PHASES = ['I', 'II', 'III']
REASONS = ['Safety', 'Funding', 'Efficacy', 'Recruitment', 'Other']


# ----------------------------------------------------------------------------- parsing
def _lit(s):
    if pd.isna(s) or s == '':
        return []
    try:
        v = ast.literal_eval(s)
        return list(v) if isinstance(v, (list, tuple)) else [v]
    except Exception:
        return [s]


def parse_icd(s):
    out = []
    for chunk in _lit(s):
        out += [c for c in _lit(chunk) if isinstance(c, str)]
    return out


def split_semi(s):
    return [] if pd.isna(s) or s == '' else [x.strip() for x in str(s).split(';') if x.strip()]


def parse(df):
    df = df.copy()
    df['dis_list'] = df.diseases_cleaned.map(lambda s: [str(x).lower() for x in _lit(s)])
    df['drug_list'] = df.drugs.map(lambda s: [str(x).lower() for x in _lit(s)])
    df['icd_list'] = df.icdcodes.map(parse_icd)
    df['icd3'] = df.icd_list.map(lambda L: sorted({c.split('.')[0] for c in L}))
    df['icd_ch'] = df.icd_list.map(lambda L: sorted({c[0] for c in L if c}))
    for c in ['matched_drugs', 'drug_targets', 'drug_actions', 'drug_pathways', 'drug_smiles']:
        df[c + '_l'] = df[c].map(split_semi)
    df['criteria'] = df.criteria.fillna('')
    df['year'] = df.start_year.fillna(df.start_year.median())
    return df


# ----------------------------------------------------------------------------- criteria structure
_num = re.compile(r'(?:≥|≤|>=|<=|>|<|\bULN\b|x\s*ULN|mg/dl|g/dl|/mm3|/ul|ml/min)', re.I)
_age = re.compile(r'(\d{1,2})\s*(?:years|yrs|year)', re.I)


def criteria_struct(text):
    t = text or ''
    low = t.lower()
    k = low.find('exclusion criteria')
    inc, exc = (t[:k], t[k:]) if k >= 0 else (t, '')
    bullets = lambda s: len(re.findall(r'\n\s*(?:-|\d+\.|•|\*)\s+', s))
    ages = [int(a) for a in _age.findall(t)]
    return dict(
        crit_len=np.log1p(len(t)), n_inc=bullets(inc), n_exc=bullets(exc),
        exc_inc_ratio=np.log1p(bullets(exc)) - np.log1p(bullets(inc)),
        n_lab_thresholds=len(_num.findall(t)),
        age_min=min(ages) if ages else -1, age_max=max(ages) if ages else -1,
        age_span=(max(ages) - min(ages)) if len(ages) > 1 else -1,
        healthy_vol=int('healthy' in low), pediatric=int(bool(re.search(r'child|pediatric|infant|adolescent', low))),
        prior_tx_failure=int(bool(re.search(r'refractory|relapsed|failed|progress(ed|ion) (on|after)', low))),
        metastatic=int('metasta' in low), pregnancy=int('pregnan' in low),
        ecog=int(bool(re.search(r'ecog|karnofsky|performance status', low))),
        life_exp=int('life expectancy' in low),
    )


def design_features(df):
    S = pd.DataFrame([criteria_struct(t) for t in df.criteria], index=df.index)
    S['n_drugs'] = df.drug_list.map(len)
    S['n_dis'] = df.dis_list.map(len)
    S['n_icd'] = df.icd_list.map(len)
    S['placebo'] = df.drug_list.map(lambda L: int(any('placebo' in d for d in L)))
    S['combo'] = df.drug_list.map(lambda L: int(any(re.search(r'\band\b|\bplus\b|\+|/', d) for d in L)))
    S['has_match'] = (df.matched_drugs_l.map(len) > 0).astype(int)
    S['n_matched'] = df.matched_drugs_l.map(len)
    S['n_targets'] = np.log1p(df.drug_targets_l.map(len))
    S['n_pathways'] = np.log1p(df.drug_pathways_l.map(len))
    S['multi_phase'] = df.phase_detail.str.contains('/').astype(int)
    S['oncology'] = df.icd_ch.map(lambda L: int('C' in L))
    return S


# ----------------------------------------------------------------------------- text
def text_fields(df):
    dis = df.dis_list.map(' '.join)
    drg = df.drug_list.map(' '.join)
    icd = df.apply(lambda r: ' '.join(['ICD_' + c for c in r.icd3] + ['CH_' + c for c in r.icd_ch]), axis=1)
    return dis, drg, icd


class TextBlock:
    """TF-IDF (or raw counts for Naive Bayes) on criteria + disease + drug + ICD tokens."""

    def __init__(self, ngram=(1, 2), counts=False, min_df=5, max_feat=40000):
        V = CountVectorizer if counts else TfidfVectorizer
        kw = {} if counts else dict(sublinear_tf=True)
        self.v = [V(ngram_range=ngram, min_df=min_df, max_features=max_feat, stop_words='english', **kw),
                  V(ngram_range=(1, 2), min_df=3, **kw),
                  V(ngram_range=(1, 1), min_df=3, **kw),
                  V(token_pattern=r'\S+', lowercase=False, min_df=3, **kw)]

    def _cols(self, df):
        return [df.criteria] + list(text_fields(df))

    def fit(self, df):
        for v, c in zip(self.v, self._cols(df)):
            v.fit(c)
        return self

    def transform(self, df, blocks=(0, 1, 2, 3)):
        return sp.hstack([self.v[i].transform(c) for i, c in enumerate(self._cols(df)) if i in blocks]).tocsr()


# ----------------------------------------------------------------------------- drugs / RDKit
_FP_CACHE = {}


def _mol_feats(smi):
    if smi in _FP_CACHE:
        return _FP_CACHE[smi]
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator, QED
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smi)
    if m is None:
        _FP_CACHE[smi] = None
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fp = gen.GetFingerprintAsNumPy(m).astype(np.uint8)
    try:
        q = QED.qed(m)
    except Exception:
        q = np.nan
    d = np.array([Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m), Descriptors.NumHDonors(m),
                  Descriptors.NumHAcceptors(m), Descriptors.NumRotatableBonds(m), Descriptors.RingCount(m), q])
    _FP_CACHE[smi] = (fp, d)
    return _FP_CACHE[smi]


DESC_NAMES = ['MolWt', 'LogP', 'TPSA', 'HBD', 'HBA', 'RotB', 'Rings', 'QED']


def drug_chem(df):
    """Per trial: element-wise max Morgan fingerprint (zeros if no matched drug) and mean descriptors
    (NaN -> filled with train median later; a has_match flag carries the missingness)."""
    FP = np.zeros((len(df), 1024), np.uint8)
    DS = np.full((len(df), len(DESC_NAMES)), np.nan)
    for i, L in enumerate(df.drug_smiles_l):
        res = [r for r in (_mol_feats(s) for s in L) if r is not None]
        if res:
            FP[i] = np.max([r[0] for r in res], 0)
            DS[i] = np.nanmean([r[1] for r in res], 0)
    return FP, pd.DataFrame(DS, columns=DESC_NAMES, index=df.index)


class MultiHot:
    def __init__(self, col, min_count=20, prefix=''):
        self.col, self.min_count, self.prefix = col, min_count, prefix

    def fit(self, df):
        from collections import Counter
        c = Counter(x for L in df[self.col] for x in set(L))
        self.vocab = sorted(k for k, v in c.items() if v >= self.min_count)
        self.idx = {k: i for i, k in enumerate(self.vocab)}
        return self

    def transform(self, df):
        rows, cols = [], []
        for r, L in enumerate(df[self.col]):
            for x in set(L):
                if x in self.idx:
                    rows.append(r); cols.append(self.idx[x])
        return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(df), len(self.vocab)))

    @property
    def names(self):
        return [self.prefix + v for v in self.vocab]


# ----------------------------------------------------------------------------- historical outcome encodings (HINT-style)
ENC_KEYS = {'drug': 'drug_list', 'disease': 'dis_list', 'icd3': 'icd3', 'target': 'drug_targets_l'}


def _phase_resid(df):
    pm = df.groupby('phase').label.mean()
    return df.label - df.phase.map(pm)


def _key_table(df, col):
    r = _phase_resid(df)
    rows = [(k, v) for L, v in zip(df[col], r) for k in set(L)]
    if not rows:
        return pd.DataFrame(columns=['s', 'n'])
    t = pd.DataFrame(rows, columns=['k', 'r']).groupby('k').r.agg(['sum', 'count'])
    t.columns = ['s', 'n']
    return t


def _apply_table(t, L, m):
    vals, cnt = [], 0
    for k in L:
        if k in t.index:
            s, n = t.loc[k, 's'], t.loc[k, 'n']
            vals.append(s / (n + m)); cnt += n
    if not vals:
        return [0.0, 0.0, 0.0, 0.0]
    return [np.mean(vals), np.min(vals), np.max(vals), np.log1p(cnt)]


def history_encode(fit_df, apply_df, m=10):
    """Smoothed success-rate residual (vs phase prior) of each drug / disease / ICD3 / target, pooled over phases,
    aggregated per trial as mean/min/max + log(#prior trials). Shrinkage m pulls rare keys toward 0."""
    out = {}
    for name, col in ENC_KEYS.items():
        t = _key_table(fit_df, col)
        A = np.array([_apply_table(t, L, m) for L in apply_df[col]])
        for j, s in enumerate(['mean', 'min', 'max', 'logn']):
            out[f'h_{name}_{s}'] = A[:, j]
    return pd.DataFrame(out, index=apply_df.index)


def history_encode_oof(df, n_splits=5, m=10, seed=0):
    """Out-of-fold version for the training set, grouped by trial_id so a multi-phase trial never encodes itself."""
    res = pd.DataFrame(index=df.index)
    parts = []
    for tr_i, te_i in GroupKFold(n_splits).split(df, groups=df.trial_id):
        parts.append(history_encode(df.iloc[tr_i], df.iloc[te_i], m))
    return pd.concat(parts).loc[df.index]


# ----------------------------------------------------------------------------- Tanimoto kNN on drug structure
def tanimoto(A, B):
    A = A.astype(np.float32); B = B.astype(np.float32)
    inter = A @ B.T
    na, nb = A.sum(1)[:, None], B.sum(1)[None, :]
    return inter / np.maximum(na + nb - inter, 1)


def tanimoto_knn(FP_fit, y_fit, phase_fit, FP_app, phase_app, k=10, exclude_self_groups=None, groups_fit=None):
    """For each trial with a matched drug: similarity-weighted mean phase-residual outcome of its k most
    structurally similar training trials, plus the top similarity. Zeros for trials without drugs."""
    has_f = FP_fit.sum(1) > 0
    has_a = FP_app.sum(1) > 0
    pm = pd.Series(y_fit).groupby(phase_fit).mean()
    r = y_fit - pd.Series(phase_fit).map(pm).values
    out = np.zeros((len(FP_app), 2))
    if has_a.sum() == 0:
        return out
    S = tanimoto(FP_app[has_a], FP_fit[has_f])
    if exclude_self_groups is not None:
        ga = exclude_self_groups[has_a][:, None]; gf = groups_fit[has_f][None, :]
        S[ga == gf] = -1
    rf = r[has_f]
    idx = np.argsort(-S, 1)[:, :k]
    sv = np.take_along_axis(S, idx, 1).clip(0)
    out[has_a, 0] = (sv * rf[idx]).sum(1) / np.maximum(sv.sum(1), 1e-6)
    out[has_a, 1] = sv[:, 0]
    return out


# ----------------------------------------------------------------------------- metrics
def metrics(y, p, t=0.5):
    y = np.asarray(y); p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return dict(F1=f1_score(y, p >= t), ROC_AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p),
                LogLoss=log_loss(y, p), n=len(y))


def phase_table(df, p, t=0.5, name=''):
    rows = []
    for ph in PHASES:
        m = (df.phase == ph).values
        rows.append(dict(model=name, phase=ph, **metrics(df.label.values[m], p[m], t)))
    out = pd.DataFrame(rows)
    return out


def summarize(df, p, name, t=0.5):
    tab = phase_table(df, p, t, name)
    s = tab[['F1', 'ROC_AUC', 'PR_AUC', 'LogLoss']].mean()
    return tab, dict(model=name, **{f'{k}_mean': v for k, v in s.items()})

from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.cluster import KMeans

KS = (10, 25, 50)


def _cluster_rate(labels_fit, y_fit, phase_fit, labels_app, m=20):
    pm = pd.Series(y_fit).groupby(phase_fit).mean()
    r = pd.Series(y_fit - pd.Series(phase_fit).map(pm).values)
    g = r.groupby(labels_fit).agg(['sum', 'count'])
    rate = g['sum'] / (g['count'] + m)
    return pd.Series(labels_app).map(rate).fillna(0).values


def build_blocks(fit, app, seed=SEED):
    t0 = time.time()
    fit = fit.reset_index(drop=True); app = app.reset_index(drop=True)
    tb = TextBlock(ngram=(1, 2)).fit(fit); tbu = TextBlock(ngram=(1, 1)).fit(fit); tbc = TextBlock(ngram=(1, 1), counts=True).fit(fit)
    acts = MultiHot('drug_actions_l', 20).fit(fit); paths = MultiHot('drug_pathways_l', 30).fit(fit)
    FPf, DSf = drug_chem(fit); FPa, DSa = drug_chem(app); med = DSf.median()
    crit_f = tb.transform(fit, blocks=(0,)); crit_a = tb.transform(app, blocks=(0,))
    svd = TruncatedSVD(100, random_state=seed).fit(crit_f)
    Zf, Za = normalize(svd.transform(crit_f)), normalize(svd.transform(crit_a))
    kms = {k: KMeans(k, n_init=4, random_state=seed).fit(Zf) for k in KS}

    def common(df, FP, DS, Z):
        return dict(tfidf=tb.transform(df), tfidf_uni=tbu.transform(df), counts=tbc.transform(df),
                    design=design_features(df).reset_index(drop=True), desc=DS.fillna(med).reset_index(drop=True),
                    fp=sp.csr_matrix(FP.astype(np.float32)), act=acts.transform(df), path=paths.transform(df),
                    phase=pd.get_dummies(df.phase).reindex(columns=PHASES, fill_value=0).astype(float).values,
                    year=df.year.values, svd=Z, **{f'cl_{k}': kms[k].predict(Z) for k in KS})
    Bf, Ba = common(fit, FPf, DSf, Zf), common(app, FPa, DSa, Za)
    y, ph, grp = fit.label.values, fit.phase.values, fit.trial_id.values
    # label-derived blocks: out-of-fold on fit, full-fit on app
    Bf['hist'] = history_encode_oof(fit).reset_index(drop=True)
    Ba['hist'] = history_encode(fit, app).reset_index(drop=True)
    Bf['tani'] = np.zeros((len(fit), 2))
    for k in KS: Bf[f'clrate_{k}'] = np.zeros(len(fit))
    for a, b in GroupKFold(5).split(fit, groups=grp):
        Bf['tani'][b] = tanimoto_knn(FPf[a], y[a], ph[a], FPf[b], ph[b])
        for k in KS: Bf[f'clrate_{k}'][b] = _cluster_rate(Bf[f'cl_{k}'][a], y[a], ph[a], Bf[f'cl_{k}'][b])
    Ba['tani'] = tanimoto_knn(FPf, y, ph, FPa, app.phase.values)
    for k in KS: Ba[f'clrate_{k}'] = _cluster_rate(Bf[f'cl_{k}'], y, ph, Ba[f'cl_{k}'])
    Bf['_t'] = time.time() - t0
    return Bf, Ba


DENSE_NAMES = {}
def dense(B, blocks):
    parts, names = [], []
    for b in blocks:
        v = B[b]
        if isinstance(v, pd.DataFrame): names += list(v.columns); v = v.values
        elif sp.issparse(v): v = v.toarray(); names += [f'{b}_{i}' for i in range(v.shape[1])]
        else:
            v = np.asarray(v, float); v = v[:, None] if v.ndim == 1 else v
            names += [b] if v.shape[1] == 1 else ([f'ph_{p}' for p in PHASES] if b == 'phase' else [f'{b}_{i}' for i in range(v.shape[1])])
        parts.append(v)
    DENSE_NAMES[tuple(blocks)] = names
    return np.hstack(parts)


from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import HistGradientBoostingClassifier


def per_phase(make, block):
    def f(Bf, fit, Ba, app):
        p = np.zeros(len(app))
        for ph in PHASES:
            a, b = (fit.phase == ph).values, (app.phase == ph).values
            X = Bf[block]; Xa = Ba[block]
            p[b] = make().fit(X[a], fit.label.values[a]).predict_proba(Xa[b])[:, 1]
        return p
    return f


def lr_pooled(C=0.3, sparse_blocks=('tfidf',), dense_blocks=('phase',)):
    def f(Bf, fit, Ba, app):
        sc = StandardScaler().fit(dense(Bf, dense_blocks))
        X = sp.hstack([Bf[s] for s in sparse_blocks] + [sp.csr_matrix(sc.transform(dense(Bf, dense_blocks)))]).tocsr()
        Xa = sp.hstack([Ba[s] for s in sparse_blocks] + [sp.csr_matrix(sc.transform(dense(Ba, dense_blocks)))]).tocsr()
        return LogisticRegression(C=C, max_iter=5000).fit(X, fit.label).predict_proba(Xa)[:, 1]
    return f


HGB_KW = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)
def hgb(blocks, **kw):
    def f(Bf, fit, Ba, app):
        m = HistGradientBoostingClassifier(**{**HGB_KW, **kw}).fit(dense(Bf, blocks), fit.label)
        return m.predict_proba(dense(Ba, blocks))[:, 1]
    return f


ORIG = 'LR per-phase, TF-IDF 1-2g, C=0.3'
D_ALL = ['phase', 'design', 'hist', 'tani', 'desc', 'act']
BASES = {'lr_phase': ORIG,
         'lr_pool': 'LR pooled: TF-IDF + dense (design,hist,tani,desc), C=0.3',
         'hgb': 'HGB: all dense + text SVD-100',   # best tree model in CV (Exp C)
         'mnb': 'Multinomial NB per-phase, BoW, alpha=1.0',
         'knn': 'kNN per-phase, TF-IDF cosine, k=50'}
BASE_FNS = {'lr_phase': per_phase(lambda: LogisticRegression(C=0.3, max_iter=5000), 'tfidf'),
            'lr_pool': lr_pooled(0.3, ('tfidf',), ('phase', 'design', 'hist', 'tani', 'desc')),
            'hgb': hgb(D_ALL + ['svd']),
            'mnb': per_phase(lambda: MultinomialNB(alpha=1.0), 'counts'),
            'knn': per_phase(lambda: KNeighborsClassifier(50, metric='cosine', weights='distance'), 'tfidf')}


def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def meta_X(P, df, keys, year=True, cap=None, center=2006.0):
    ph = pd.get_dummies(df.phase).reindex(columns=PHASES, fill_value=0).astype(float).values
    cols = [logit(P[k]) for k in keys] + [ph[:, i] for i in range(3)]
    if year:
        yr = df.year.values.astype(float)
        if cap is not None: yr = np.minimum(yr, cap)
        yr = (yr - center) / 5
        cols += [ph[:, i] * yr for i in range(3)]
    return np.column_stack(cols)


class Stacker:
    def __init__(self, keys, year=True, cap=None, C=1.0):
        self.keys, self.year, self.cap, self.C = keys, year, cap, C
    def fit(self, P_oof, df):
        self.m = LogisticRegression(C=self.C, max_iter=2000, fit_intercept=False).fit(meta_X(P_oof, df, self.keys, self.year), df.label)
        return self
    def predict(self, P, df, cap='default'):
        return self.m.predict_proba(meta_X(P, df, self.keys, self.year, self.cap if cap == 'default' else cap))[:, 1]


