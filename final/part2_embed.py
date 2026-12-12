"""Final Part 2, step 1: frozen pretrained sentence embeddings of the trial text (HINT-style criteria encoding).

HINT embeds every eligibility criterion with BioBERT and pools inclusion and exclusion criteria separately.
We do the same with a frozen sentence encoder (no fine-tuning):
  * criteria are split into bullets; every *unique* bullet is encoded once (165k unique of 224k);
  * per trial: mean of inclusion-bullet vectors, mean of exclusion-bullet vectors (zeros if a section is empty);
  * diseases and drug names are encoded as one short string each.

Usage:  python part2_embed.py <tag>      tag in {minilm, pubmedbert}
Output: ../data/cache/emb_<tag>.npz with arrays ID, inc, exc, dis, drug, n_inc, n_exc (L2-normalised vectors).
Runtime on a laptop CPU (Apple M2, 4 threads): minilm ~5 min, pubmedbert ~25 min.
"""
import os, re, sys, time, ast
import numpy as np, pandas as pd

MODELS = {'minilm': 'sentence-transformers/all-MiniLM-L6-v2',          # general-domain, 384-d, 6 layers
          'pubmedbert': 'NeuML/pubmedbert-base-embeddings'}            # PubMedBERT fine-tuned for sentence similarity, 768-d
DATA_DIR = os.environ.get('P2_DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
OUT_DIR = os.path.join(DATA_DIR, 'cache')

_HDR = re.compile(r'(?i)^(inclusion|exclusion)\s+criteria\s*:?$')
_MARK = re.compile(r'^(?:[-•*]|\d+[.)]|[a-z][.)]|[ivx]+[.)])\s+', re.I)


def split_criteria(text):
    """Return (inclusion bullets, exclusion bullets). Bullets are separated by blank lines in the CT.gov format;
    wrapped lines are joined and the bullet marker is stripped."""
    t = text if isinstance(text, str) else ''
    k = t.lower().find('exclusion criteria')
    inc, exc = (t[:k], t[k:]) if k >= 0 else (t, '')

    def bullets(s):
        out = []
        for chunk in re.split(r'\n\s*\n', s):
            c = _MARK.sub('', re.sub(r'\s+', ' ', chunk).strip()).strip()
            if len(c) >= 4 and not _HDR.match(c):
                out.append(c)
        return out
    return bullets(inc), bullets(exc)


def _lit(s):
    if pd.isna(s) or s == '':
        return []
    try:
        v = ast.literal_eval(s)
        return list(v) if isinstance(v, (list, tuple)) else [v]
    except Exception:
        return [s]


def main(tag):
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.concat([pd.read_csv(os.path.join(DATA_DIR, f'outcome_{s}.csv')) for s in ('train', 'val', 'test')],
                   ignore_index=True)
    S = df.criteria.map(split_criteria)
    dis = df.diseases_cleaned.map(lambda s: '; '.join(str(x) for x in _lit(s)) or 'none')
    drug = df.drugs.map(lambda s: '; '.join(str(x) for x in _lit(s)) or 'none')

    uniq = sorted({b for i, e in S for b in i + e} | set(dis) | set(drug), key=len)   # length-sorted = less padding
    print(f'{tag}: {len(df)} rows, {len(uniq)} unique strings', flush=True)
    model = SentenceTransformer(MODELS[tag], device='cpu')
    model.max_seq_length = 128
    t0 = time.time()
    # encode in chunks and checkpoint each one, so an interrupted run resumes where it stopped
    part_dir = os.path.join(OUT_DIR, f'emb_{tag}_parts'); os.makedirs(part_dir, exist_ok=True)
    CH = 16384
    chunks = []
    for c in range(0, len(uniq), CH):
        f = os.path.join(part_dir, f'{c:07d}.npy')
        if not os.path.exists(f):
            np.save(f, model.encode(uniq[c:c + CH], batch_size=128, show_progress_bar=False, convert_to_numpy=True,
                                    normalize_embeddings=True).astype(np.float32))
            print(f'  {min(c + CH, len(uniq))}/{len(uniq)} strings, {time.time() - t0:.0f}s', flush=True)
        chunks.append(np.load(f))
    E = np.concatenate(chunks)
    print(f'encoded in {time.time() - t0:.0f}s, dim {E.shape[1]}', flush=True)
    idx = {s: i for i, s in enumerate(uniq)}
    d = E.shape[1]

    def pool(L):
        if not L:
            return np.zeros(d, np.float32)
        v = E[[idx[b] for b in L]].mean(0)
        return v / max(np.linalg.norm(v), 1e-8)

    np.savez_compressed(
        os.path.join(OUT_DIR, f'emb_{tag}.npz'), ID=df.ID.values.astype(str),
        inc=np.stack([pool(i) for i, _ in S]), exc=np.stack([pool(e) for _, e in S]),
        dis=E[[idx[s] for s in dis]], drug=E[[idx[s] for s in drug]],
        n_inc=S.map(lambda x: len(x[0])).values, n_exc=S.map(lambda x: len(x[1])).values)
    print('saved', os.path.join(OUT_DIR, f'emb_{tag}.npz'), flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'minilm')
