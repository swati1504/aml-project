"""Final Part 2, step 2: fit every base model on every split and cache its predictions.

    python part2_experiments.py dev     # val (fit train) + 5 grouped CV folds of train      -> model selection
    python part2_experiments.py final   # test (fit train+val) + 5 grouped folds of train+val -> Kaggle submission
    python part2_experiments.py th      # temporal holdout: fit <= 2009, predict 2010-2013    -> time-shift check
    python part2_experiments.py all

Resumable: predictions are cached in ../data/cache/p2_preds.pkl, keyed (model, split); only missing ones are computed.
Needs ../data/cache/emb_{minilm,pubmedbert}.npz from part2_embed.py. Analysis: part2_analysis.ipynb.
Runtime (Apple M2 CPU): dev ~35 min, final ~35 min, th ~25 min.
"""
import sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
import midterm_lib as M
import p2lib as L

# ---------------------------------------------------------------------------- model registry
MID = {f'mid_{k}': f for k, f in M.BASE_FNS.items()}          # the 5 midterm base models, unchanged


MLP_KW = dict(epochs=10, hidden=128, drop=0.5, in_drop=0.3, wd=0.1)   # tuned on val + 2 CV folds (MiniLM)


def new_models(tag):
    D = L.D_NEW(tag)
    return {
        # frozen-embedding representation (alpha / C tuned on val + 2 CV folds)
        f'lr_emb_{tag}': L.lr_emb(tag, C=0.3, alpha=0.5),                       # TF-IDF + embeddings + dense
        f'lr_embonly_{tag}': L.lr_emb(tag, C=0.3, alpha=1.0, with_tfidf=False), # embeddings + dense, no TF-IDF
        f'hgb_emb_{tag}': M.hgb(D),                                              # midterm HGB inputs + emb PCA + eknn
        # two-part model: P(stopped) and P(success | not stopped), same inputs as hgb_emb
        f'hurdle_{tag}': L.hurdle_parts(D),
        # PyTorch MLP on embeddings + dense: single-task, multi-task (stop + reasons), factorised two-part
        f'mlp_single_{tag}': L.mlp(tag, 'single', **MLP_KW),
        f'mlp_mt_{tag}': L.mlp(tag, 'mt', aux=0.5, **MLP_KW),
        f'mlp_hurdle_{tag}': L.mlp(tag, 'hurdle', aux=0.5, **MLP_KW),
    }


def extra_models(tag):
    D = L.D_NEW(tag)
    return {
        f'cb_emb_{tag}': L.catboost(D),                                          # CatBoost, same inputs as hgb_emb
        'cb_mid': L.catboost(L.D_MID),                                           # CatBoost on the midterm HGB inputs
        'hurdle_mid': L.hurdle_parts(L.D_MID),                                   # two-part HGB without embeddings
        'hurdle_lr': L.hurdle_lr(),                                              # two-part pooled LR (TF-IDF + dense)
        'hurdle_cb': L.hurdle_cb(L.D_MID),                                       # two-part CatBoost, midterm HGB inputs
        f'hurdle_cb_{tag}': L.hurdle_cb(D),                                      # two-part CatBoost + embedding features
    }


def sweep_models(tag='minilm'):
    """Auxiliary-loss weight sweep for the multi-task MLP (hyper-parameter figure). aux=0 is single-task."""
    return {f'mlp_mt_{tag}_aux{a}': L.mlp(tag, 'mt', aux=a, **MLP_KW) for a in (0.25, 1.0, 2.0)}


# models fit on the final (train+val -> test) and temporal-holdout splits: everything the analysis notebook stacks
FINAL_KEEP = list(MID) + ['cb_emb_pubmedbert', 'hurdle_cb_pubmedbert', 'lr_emb_pubmedbert', 'mlp_mt_pubmedbert',  # final stack
                          'cb_mid', 'hurdle_cb']                                                               # controls


def finish(P, splits):
    groups = {L._group(s) for s in splits}
    for tag in ('minilm', 'pubmedbert'):
        L.derived(P, f'hurdle_{tag}', lambda s, c: (1 - s) * c, [f'hurdle_{tag}/stop', f'hurdle_{tag}/comp'], splits)
    for n in ('hurdle_mid', 'hurdle_lr', 'hurdle_cb', 'hurdle_cb_pubmedbert'):
        L.derived(P, n, lambda s, c: (1 - s) * c, [f'{n}/stop', f'{n}/comp'], splits)
    L.save_preds(P, groups)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'dev'
    which = ('dev', 'final', 'th') if which == 'all' else (which,)
    train, val, test = L.load_data()
    S = L.make_splits(train, val, test, which)
    P = L.load_preds()
    t0 = time.time()
    # dev: everything (selection + ablations); final / th: only what the analysis notebook uses
    models = {**MID}
    for tag in ('minilm', 'pubmedbert'):
        models.update(new_models(tag))
    models.update(extra_models('pubmedbert'))
    if 'dev' in which:
        models.update(sweep_models('minilm'))
    else:
        keep = set(sys.argv[2].split(',')) if len(sys.argv) > 2 else set(FINAL_KEEP)
        models = {k: v for k, v in models.items() if k in keep}
    P = L.run(models, S, P)
    finish(P, S)
    print(f'done {which} in {time.time() - t0:.0f}s', flush=True)
