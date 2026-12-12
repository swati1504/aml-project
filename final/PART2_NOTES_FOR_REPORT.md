# Final Project Part 2: notes for the write-up (improved model)

Everything here comes from the code in `final/`. Raw numbers are in `final/outputs/p2f_*.csv`, and figures are in `final/figures/p2f_*.png`.

Same layout as Part 1: three notebooks, run in order from `final/`, each handing its results to the next through files.

| Notebook | What it does | Runtime (M2, 8 GB, CPU) |
|---|---|---|
| `part2_step1_embeddings.ipynb` | Frozen sentence embeddings (PubMedBERT; MiniLM as a general-domain control) of the criteria (inclusion and exclusion pooled separately, as in HINT), disease names and drug names → `data/cache/emb_*.npz` | ~50 min + ~8 min |
| `part2_step2_base_models.ipynb` | The midterm feature/model code (**copied verbatim**, as in `part1_step0_reproduce_midterm.ipynb`) + the new features and learners. Fits every base model on every split (dev: val + 5 CV folds; final: test + 5 folds of train+val; temporal holdout) → prediction cache. Ends with a reproducibility check. | ~1.5 h from scratch; seconds with the cache |
| `part2_analysis.ipynb` | Stacking, all tables, ablations, significance, temporal holdout, stopping-reason analysis, figures, Kaggle file | ~1 min |

Data: the Part 2 Kaggle CSVs plus `stopping_reason_{train,val}.csv` go in `data/` at the repo root (git-ignored). Extra packages: `sentence-transformers`, `torch`, `catboost`.

**Kaggle file to submit: `final/outputs/part2_final_submission.csv`** (1,500 rows, `ID,label`, in `sample_submission.csv` order).
Optional second submission (diagnostic, see §3.8): `final/outputs/part2_final_submission_alt_midterm_level.csv`.

**Conventions** (same as the midterm and Part 1):
- Val metrics are means over the three phases. The test set has 500 trials per phase, so this matches its weighting.
- CV = 5-fold GroupKFold on `trial_id` within `outcome_train.csv`.
- **Midterm model** = the Midterm Part 2 final model (stacked LR over 5 bases + per-phase start-year trend).
  - It is re-fit here with the same code and library versions as the final model, so the comparison is like-for-like: val LL **0.570** (Part 1's step0 run gave 0.568; the difference is library versions in HGB).
  - The stopping-reason and beyond-log-loss sections use the exact val predictions analysed in Part 1, so those tables line up with Part 1 Q3/Q4.
- Stopping-reason labels are used **only as training targets**, never as inputs. No test trial has one, and none is needed at prediction time.

## Checklist: what the spec asks in Part 2, and where it is below
| Spec | Where |
|---|---|
| Improved model, fit on train, selected on val | §2 Method, §3 Results |
| Comparison with the midterm model, ablations / controlled comparisons | §3.1–3.4 (representation, two-part, learner, stack ladder, leave-one-out) |
| Test predictions submitted to Part 2 Kaggle (log loss) | §3.8 (public LB **0.58143**) |
| Compare with Midterm (0.59274) and HINT (0.61076) | §3.8, §4 |
| (a) Midterm limitations that motivated the change | §4(a) |
| (b) Predictive / structural gains of the final model | §4(b) |
| (c) Why the final model beats HINT (theory + evidence) | §4(c) |
| Results: Kaggle, validation metrics, **stopping-reason analysis** | §3.6 |
| Code + figures in `final/` | table above; figures listed at the end |

---

## Abstract (draft)
The midterm model was a well-calibrated stack of bag-of-words and hand-built-feature learners. Its remaining error was in ranking, and it ignored two things: what the criteria text *means*, and that failures come in two kinds.
The final model adds three ideas:
1. **Frozen biomedical sentence embeddings** (PubMedBERT) of the inclusion and exclusion criteria, diseases and drugs, plus a **similar-trial outcome** feature that retrieves the 25 most similar past trials in that space.
2. A **two-part model** that uses the stopping-reason labels as training targets: P(success) = (1 − P(stopped)) · P(success | completed).
3. Stronger, more diverse base learners: CatBoost, a TF-IDF + embedding LR, and a multi-task MLP with auxiliary stopping-reason heads. They are combined by a non-negative logistic stacker that keeps the midterm's per-phase start-year trend.

Results:
- Cross-fitted CV log loss improves from 0.586 to **0.571**, and val log loss from 0.570 to **0.561** (ROC-AUC 0.758 → 0.765, CV 0.739 → 0.756). The final model is better in all 5 CV folds.
- Temporal holdout (fit ≤2009 → predict 2010–13): **0.545 vs 0.560**. The gain survives a time shift.
- Kaggle test log loss (public LB): **0.58143**, vs 0.59274 (midterm) and 0.61076 (pretrained HINT).

---

## 1. Data facts that motivated the design (train + val, `p2f_failure_modes_by_*.csv`, Fig. 1)
- **42% of failures stopped early** (1,701 of 4,028 failed trials have a stopping reason; every stopped trial is a failure).
  The rest ran to completion and missed their endpoint.
- **The mix differs by phase:**

  | Phase | n | Success | Stopped | Share of failures that stopped | Success if completed |
  |---|---|---|---|---|---|
  | I | 1,161 | 0.567 | 0.254 | **0.59** | 0.76 |
  | II | 4,451 | 0.476 | 0.230 | 0.44 | 0.62 |
  | III | 3,438 | 0.654 | 0.111 | 0.32 | 0.74 |

  A Phase I trial that completes usually "succeeds". Phase I failure is mostly about **not finishing** (recruitment, funding, safety), a different question from Phase III's efficacy failures.
- **Both parts drift over time.** Phase III 12–13: stopped 4%, success given completed 0.94; for ≤2004 trials it was 13% and 0.56. The midterm's year trend models only the sum of the two.
- Part 1 Q3 showed that **early stops (68% recruitment) are partly visible in the eligibility design**, while efficacy failures are not.
  This is why a separate stop model, trained on a target that is cleaner than "failure", should help.

---

## 2. Method: the final model

**Inputs (new):**
- **Frozen text embeddings.**
  - Criteria are split into bullets. Inclusion and exclusion bullets are embedded separately and mean-pooled (as in HINT; mean 11 inclusion / 10 exclusion bullets per trial). Disease names and drug names are embedded as strings.
  - 4 × 768-d with `NeuML/pubmedbert-base-embeddings`: PubMedBERT (Gu et al. 2021) fine-tuned as a sentence-transformer, mean pooling, unit-normalised. No fine-tuning on our labels.
  - A general-domain control: `all-MiniLM-L6-v2` (4 × 384-d).
- **`Epca`**: 16 PCA components per embedding part, fit on the fit split only (compact inputs for trees).
- **`eknn`: similar-trial outcomes.**
  - For each trial, the cosine-similarity-weighted, phase-centred outcome of its 25 most similar *training* trials, in two spaces: criteria (inc + exc) and indication + intervention (disease + drug).
  - Plus the top and mean similarity. Out-of-fold (grouped) on the fit split, exactly like the midterm's `hist` / `tani` blocks.
  - This generalises the midterm's exact-ID track record to *semantically similar* trials. It also covers the 54% of rows without a matched drug.
- **Targets:** `label`, plus `stopped` and 5 reason indicators (training only).

**Base learners** (all are fit on the fit split only; val = fit on train):

| Key | Learner | Inputs |
|---|---|---|
| `mid_lr_phase`, `mid_lr_pool`, `mid_hgb`, `mid_mnb`, `mid_knn` | the 5 midterm bases, unchanged | midterm |
| `cb_emb_pubmedbert` | CatBoost (800 it, lr 0.03, depth 6, l2 5, rsm 0.5) | midterm dense + SVD + Epca + eknn |
| `hurdle_cb_pubmedbert` | **two-part CatBoost**: P(stop) model on all trials × P(success \| completed) model on completed trials | same |
| `lr_emb_pubmedbert` | pooled LR, C = 0.3 | TF-IDF + 0.5 × raw embeddings + standardised dense + eknn |
| `mlp_mt_pubmedbert` | PyTorch MLP 128-64, GELU, dropout 0.5, input dropout 0.3, AdamW wd 0.1, 10 epochs, mean of 3 seeds; **multi-task**: success head + stopped head + 5 reason heads (masked to stopped trials), auxiliary loss weight 0.5 | embeddings + standardised dense + eknn |

**Stacker** (same form as the midterm):
- Logistic regression on the logits of the base predictions, with per-phase intercepts and a per-phase (start_year − 2006)/5 trend. It is fit on 5-fold grouped out-of-fold predictions; start year is capped at 2013 for test.
- **New: base-model weights constrained ≥ 0** (Breiman 1996; intercepts and slopes free). Unconstrained, a larger stack gave large negative weights to correlated bases (e.g. −0.3 / −0.5 on two-part LR parts). That is fitting noise, and it extrapolates badly under a time shift.
  The constraint costs nothing in accuracy (final model: val 0.5609 vs 0.5608, CV 0.5712 vs 0.5710).
- Test: every base model is refit on train + val; the stacker is fit on 5-fold OOF predictions over train + val. Predictions are clipped to [0.02, 0.98], as in the midterm.

**How the design was selected** (honest accounting):
- Light tuning on val + 2 grouped CV folds of train: LR C ∈ {0.1, 0.3, 1}, embedding scale α ∈ {0.25, 0.5, 1}; MLP width, dropout, weight decay and epochs.
  The first MLP (20 epochs, dropout 0.3) overfit badly; 10 epochs with heavy dropout fixed it.
  - **Caveat:** this tuning used the MiniLM inputs, and those MiniLM embeddings later turned out to be corrupted by a checkpoint-ordering bug (see "Reproducibility" below).
    The settings were kept as they were, without re-tuning, for every model, including the PubMedBERT ones. So the PubMedBERT models run at fixed, not-specifically-tuned settings. That is conservative, not optimistic.
- CatBoost settings were not tuned.
- The final stack was chosen on **cross-fitted CV log loss** among ~15 candidate stacks. Their spread (±0.002) is much smaller than the gain over the midterm (0.014), so the selection effect is minor.
- Apart from that tuning, val was used only to confirm.

---

## 3. Results

### 3.1 Base models (`p2f_base_models.csv`)
| Model | val LL | val AUC | CV LL | CV AUC |
|---|---|---|---|---|
| mid_lr_phase (original midterm LR) | 0.5888 | 0.736 | 0.6039 | 0.709 |
| mid_lr_pool | 0.5797 | 0.746 | 0.5973 | 0.726 |
| mid_hgb | 0.5794 | 0.750 | 0.5973 | 0.730 |
| mid_knn | 0.6090 | 0.709 | 0.6234 | 0.692 |
| CatBoost, midterm inputs | 0.5731 | 0.753 | 0.5899 | 0.738 |
| two-part CatBoost, midterm inputs | 0.5646 | 0.761 | 0.5873 | 0.738 |
| LR TF-IDF + PubMedBERT | 0.5758 | 0.749 | 0.5850 | 0.740 |
| MLP multi-task, PubMedBERT | 0.5783 | 0.750 | 0.5816 | 0.745 |
| CatBoost + PubMedBERT | 0.5666 | 0.761 | 0.5786 | 0.750 |
| **two-part CatBoost + PubMedBERT** | **0.5632** | **0.761** | **0.5760** | **0.752** |
| *Midterm stack (5 bases), for reference* | *0.5698* | *0.758* | *0.5855* | *0.739* |

**The best single new model (two-part CatBoost + PubMedBERT) beats the whole midterm stack**, on val and in CV.

### 3.2 Controlled comparisons (one factor at a time)

**(i) Text representation** (`p2f_representation.csv`, Fig. 2). CV log loss for the same learner with the same other inputs; only the embedding changes:

| Learner | none | MiniLM | PubMedBERT |
|---|---|---|---|
| pooled LR | 0.5973 | 0.5874 | **0.5850** |
| HGB | 0.5973 | 0.5886 | **0.5879** |
| two-part HGB | 0.5962 | 0.5859 | **0.5845** |
| CatBoost | 0.5899 | – | **0.5786** |
| two-part CatBoost | 0.5873 | – | **0.5760** |
| MLP multi-task | – | 0.5865 | **0.5816** |

Val log loss, none / MiniLM / PubMedBERT:
- pooled LR 0.5797 / **0.5723** / 0.5758
- HGB 0.5794 / **0.5739** / 0.5805
- two-part HGB 0.5717 / **0.5712** / 0.5756
- MLP – / **0.5727** / 0.5783

- **Frozen sentence embeddings help every learner.** In CV, PubMedBERT improves each learner by 0.009–0.012, and MiniLM by 0.009–0.010 where both were run.
- **Biomedical vs general-domain matters little.**
  - PubMedBERT is ahead of MiniLM in CV by only 0.001–0.005; the largest gap is for the MLP, which sees the raw vectors.
  - On val, MiniLM is ahead in every row.
  - Both differences are within the noise of either split.
- *What matters is a semantic representation at all*, not biomedical pretraining specifically. Paraphrases and synonyms land close together, and similar past trials can be retrieved (`eknn`).
  We kept PubMedBERT because it was slightly best in CV, the selection criterion. MiniLM would have done about as well.
- These are the corrected MiniLM numbers. An earlier MiniLM file was corrupted (see "Reproducibility"); with it, MiniLM looked useless, which would have been a wrong conclusion.

**(ii) Two-part model vs single model, same learner and inputs** (`p2f_two_part.csv`):

| Learner | CV LL single → two-part | val LL single → two-part | val ΔLL Phase I / II / III |
|---|---|---|---|
| HGB, midterm inputs | 0.5973 → **0.5962** | 0.5794 → **0.5717** | −0.016 / −0.006 / −0.002 |
| pooled LR, midterm inputs | 0.5973 → **0.5961** | 0.5797 → **0.5770** | −0.008 / −0.001 / +0.001 |
| CatBoost, midterm inputs | 0.5899 → **0.5873** | 0.5731 → **0.5646** | −0.018 / −0.001 / −0.007 |
| HGB + PubMedBERT | 0.5879 → **0.5845** | 0.5805 → **0.5756** | −0.008 / −0.011 / +0.004 |
| CatBoost + PubMedBERT | 0.5786 → **0.5760** | 0.5666 → **0.5632** | −0.014 / −0.000 / +0.004 |

- **The two-part decomposition improves every tree and linear learner, in CV and on val.**
- **The gain is largest in Phase I**, where 59% of failures are early stops.
- The components are good at their own jobs: the stop model has val AUC **0.75** (stopped vs not), and the completed model has AUC **0.77** on completed val trials.
- For the MLP, factorising the output (`mlp_hurdle`) did *not* help (CV 0.5825 vs 0.5816 for multi-task heads). The stop information works there better as an auxiliary loss than as a hard factorisation.

**(iii) Learner, same inputs.** CatBoost vs sklearn HGB on identical midterm inputs: CV 0.5899 vs 0.5973, val 0.5731 vs 0.5794.
Ordered boosting and symmetric trees overfit less on 8k noisy rows with high-cardinality target-encoded features (Prokhorenkova et al. 2018).

**(iv) Multi-task auxiliary heads** (`p2f_mlp_aux_sweep.csv`, Fig. 5).
- MiniLM inputs, auxiliary weight 0 / 0.25 / 0.5 / 1 / 2:
  - CV LL 0.5887 / 0.5870 / **0.5865** / 0.5876 / 0.5919
  - val LL 0.5766 / 0.5741 / 0.5727 / **0.5720** / 0.5745
  - CV AUC 0.736 → 0.738 (at 0.5) → 0.734 (at 2)
- PubMedBERT inputs, single → multi-task (weight 0.5): CV LL 0.5858 → **0.5816**, val 0.5817 → **0.5783**.
- **A moderate auxiliary weight helps the MLP in CV and on val, with both encoders** (−0.002 to −0.004). The stopped/reason supervision acts as a regulariser and a source of extra signal (Caruana 1997).
- Too much weight (2.0) starts to hurt: the auxiliary tasks crowd out the main one. Weight 0.5 (used throughout) is the CV optimum.
- Inside the final stack, swapping the multi-task MLP for the single-task one changes nothing (≤0.0001). The benefit is real for the MLP but redundant once the two-part CatBoost carries the stop signal.

### 3.3 Stack ladder and ablations (`p2f_stacks.csv`, Fig. 3)
| Stack | bases | val LL | val AUC | CV LL | CV AUC |
|---|---|---|---|---|---|
| **Midterm stack (5 bases + year)** | 5 | 0.5698 | 0.758 | 0.5855 | 0.739 |
| + CatBoost (midterm inputs) | 6 | 0.5679 | 0.760 | 0.5834 | 0.741 |
| + two-part HGB & LR (midterm inputs) | 9 | 0.5677 | 0.761 | 0.5851 | 0.740 |
| + two-part CatBoost (midterm inputs) | 6 | 0.5637 | 0.764 | 0.5824 | 0.743 |
| + MiniLM models (LR, HGB, two-part HGB, MLP) | 9 | 0.5622 | 0.763 | 0.5756 | 0.750 |
| + PubMedBERT models (LR, HGB, two-part HGB, MLP) | 9 | 0.5652 | 0.762 | 0.5734 | 0.754 |
| **FINAL: + CatBoost, two-part CatBoost, LR, MLP-MT (PubMedBERT)** | 9 | **0.5609** | **0.765** | **0.5712** | **0.756** |
| final, unconstrained stacker | 9 | 0.5608 | 0.766 | 0.5710 | 0.756 |
| final without year trend | 9 | 0.5597 | 0.766 | 0.5715 | 0.756 |
| final − two-part CatBoost | 8 | 0.5626 | 0.764 | 0.5724 | 0.755 |
| final − CatBoost | 8 | 0.5615 | 0.764 | 0.5717 | 0.756 |
| final − LR (TF-IDF + PubMedBERT) | 8 | 0.5608 | 0.766 | 0.5711 | 0.756 |
| final − MLP-MT | 8 | 0.5606 | 0.763 | 0.5717 | 0.755 |
| final − all 5 midterm bases | 4 | 0.5621 | 0.764 | 0.5714 | 0.756 |
| final, MiniLM instead of PubMedBERT (LR, MLP) | 9 | 0.5593 | 0.766 | 0.5717 | 0.755 |

**What the ladder shows**
- **The embeddings are the largest single gain in CV:** −0.012 for the PubMedBERT models, −0.010 for the same models with MiniLM.
  The two-part CatBoost is the largest on val (−0.006 with midterm inputs alone). Both are needed for the final −0.014 CV / −0.009 val.
- **The encoder choice is within noise at the stack level.**
  - PubMedBERT models vs MiniLM models: CV 0.5734 vs 0.5756, but val 0.5652 vs 0.5622.
  - Swapping the final model's LR and MLP to MiniLM: CV +0.0005, val −0.0016.
- **Leave-one-out:** removing the two-part CatBoost costs the most (+0.0017 val, +0.0012 CV). CatBoost and MLP-MT cost +0.0005 CV each.
  The LR base is redundant given the others (±0.0001). The 5 midterm bases add little (+0.0002 CV, +0.0012 val). The four new bases together carry the model.
- **Year trend:** it helps in CV (0.5715 → 0.5712) and hurts slightly on val (0.5597 → 0.5609). Both are within noise. It is kept for test, where the time shift is real: it was worth 0.005 Kaggle log loss for the midterm (Part 1 Q2), and see the temporal holdout below.

**Final stacker weights** (fit on train OOF; logit scale, ≥ 0): two-part CatBoost 0.35, CatBoost 0.21, MLP-MT 0.18, LR 0.16, midterm kNN 0.06, midterm per-phase LR 0.05, other midterm bases 0.
Year slopes: Phase III +0.27, Phase I −0.04, Phase II −0.01. The midterm stacker had HGB 0.40, pooled LR 0.31, per-phase LR 0.26, kNN 0.09.

### 3.4 Per phase (`p2f_per_phase.csv`)
| | Phase I | Phase II | Phase III | mean |
|---|---|---|---|---|
| val LL midterm (Part 1 preds) → final | 0.580 → **0.570** | 0.599 → **0.588** | 0.526 → **0.525** | 0.568 → **0.561** |
| val AUC midterm → final | 0.763 → **0.764** | 0.735 → **0.747** | **0.784** → 0.783 | 0.761 → **0.765** |
| CV LL midterm (re-fit) → final | 0.627 → **0.614** | 0.606 → **0.594** | 0.523 → **0.506** | 0.586 → **0.571** |
| CV AUC midterm → final | 0.694 → **0.711** | 0.726 → **0.742** | 0.789 → **0.808** | 0.739 → **0.756** |

- The gain comes from Phases I and II on val, and from all three phases in CV.
- Phase III val is unchanged (363 trials; the CV gain there is the larger and more reliable signal).

### 3.5 Is it real? (`p2f_crossfit_folds.csv`, `p2f_bootstrap_vs_midterm.csv`)
- **Cross-fitted CV:** the final model is better than the midterm in **5/5 folds** on log loss (gains 0.009–0.022), ROC-AUC and PR-AUC; F1 is better in 3/5.
- **Paired bootstrap on val** (B = 1000, within-phase resampling), final − midterm re-fit:
  - log loss −0.0086, 95% CI [−0.020, +0.002], P(final better) = 0.94
  - ROC-AUC +0.007, CI [−0.007, +0.020], P = 0.83
  - PR-AUC +0.011, CI [−0.004, +0.028], P = 0.91
  - Against the Part 1 midterm predictions (val LL 0.568): log loss −0.0069, CI [−0.018, +0.004], P = 0.88; ROC-AUC +0.004, P = 0.70; PR-AUC +0.006, P = 0.76.
- **Reading:** val alone (1,013 trials) cannot separate the models at 95%. The 8,037-trial CV, where the gain is consistent across folds, is the stronger evidence.

### 3.6 Stopping-reason analysis (ground truth, `p2f_error_by_reason.csv`, Fig. 4)
Same protocol as Part 1 Q3: among val failures, the fraction **predicted successful** at p ≥ 0.5. The midterm column is the exact Part 1 Q3 numbers. Also shown: the mean P(stopped) from the final model's stop component.

| Reason | n | Midterm error | Final error | Final 95% CI | Mean P(success) midterm → final | Mean P(stopped), final |
|---|---|---|---|---|---|---|
| Safety | 21 | 0.29 | 0.38 | [0.21, 0.59] | 0.43 → 0.42 | 0.31 |
| Funding | 9 | 0.33 | 0.33 | [0.12, 0.65] | 0.49 → 0.46 | 0.35 |
| Efficacy | 20 | 0.70 | 0.70 | [0.48, 0.86] | 0.58 → 0.56 | **0.16** |
| Recruitment | 135 | 0.31 | 0.33 | [0.25, 0.41] | 0.41 → 0.38 | **0.34** |
| Other | 34 | 0.50 | 0.50 | [0.34, 0.66] | 0.49 → 0.48 | 0.21 |
| All annotated | 198 | 0.35 | 0.37 | [0.31, 0.44] | 0.43 → 0.41 | 0.31 |
| *No stopping reason (completed failures)* | 254 | 0.39 | **0.37** | [0.31, 0.43] | 0.45 → 0.44 | 0.19 |

**Insights**
1. **The final model pushes stopped failures down, but mostly not across 0.5.**
   Mean P(success) falls for every stopped category (0.43 → 0.41 overall; Recruitment 0.41 → 0.38), but the error at 0.5 does not change beyond 1–2 trials per category.
   The gains in §3.3–3.5 are in **ranking and probability quality**, which log loss rewards, not in hard decisions at a fixed 0.5 cut-off.
2. **The stop model "knows" which failures were stops.**
   - Mean P(stopped) is 0.31–0.35 for Safety, Funding and Recruitment failures, versus 0.16 for Efficacy failures and 0.19 for completed failures.
   - Among val failures it ranks stopped above completed ones with AUC 0.66; over all val trials it separates stopped from not-stopped with AUC 0.75.
   - Efficacy stops look like completed trials (0.16), consistent with Part 1: efficacy is decided by the trial, not visible at registration.
   - Recruitment stops are the most recognisable, and they are 68% of annotated failures.
3. **Efficacy is still the blind spot (70% error, unchanged).** None of the new inputs carries information about whether the drug works. This remains the main limit of registration-time prediction.
4. **Completed-but-failed trials improve the most** (0.39 → 0.37 error). The completed-trial model in the two-part decomposition is trained on a cleaner target: it is not diluted by stops that have different causes.
5. **By phase:** Recruitment errors fall in Phase I (0.38 → 0.29, n = 24), where the two-part model helps most, but rise in Phase II (0.22 → 0.27, n = 90).
   Phase III annotated failures stay the hardest (0.59 for both models), for the base-rate reason given in Part 1 Q3.
6. **Small cells:** Funding (n = 9), Efficacy (20) and Safety (21) have CIs ±0.2–0.3 wide. Only All annotated, Recruitment and the no-reason reference support firm conclusions. Per-phase cells are in the CSV.

### 3.7 Beyond log loss (`p2f_metrics_beyond_logloss.csv`; same metrics as Part 1 Q4; midterm = Part 1 predictions)
| mean over phases | Midterm | Final |
|---|---|---|
| Log loss | 0.568 | **0.561** |
| ROC-AUC | 0.761 | **0.765** |
| PR-AUC, failure positive | 0.688 | **0.705** |
| Brier skill vs base rate | 0.19 | **0.20** |
| ECE | 0.059 | 0.060 |
| Failures caught @ 0.5 / successes kept @ 0.5 | 0.59 / 0.76 | 0.59 / 0.75 |
| Failures caught / successes kept @ base-rate threshold | 0.71 / 0.69 | **0.72** / 0.69 |

- **The improvement is in ranking failures** (failure-PR-AUC +0.017, the largest relative change), not in calibration. Calibration was already good (ECE unchanged).
  This is exactly where Part 1 Q4 said the room was.
- Phase III failure-PR-AUC is unchanged (0.62). Phase I (0.70 → 0.73) and Phase II (0.75 → 0.76) improve.
- Decisions at a fixed threshold barely move, consistent with §3.6.

### 3.8 Test set and Kaggle (`p2f_test_comparison.csv`, Fig. 6)
Final fit: all base models refit on train + val; the stacker is fit on 5-fold OOF predictions over train + val; start year capped at 2013; predictions clipped to [0.02, 0.98].
Stacker weights at this fit: two-part CatBoost 0.31, MLP-MT 0.22, LR 0.22, CatBoost 0.13, midterm HGB 0.09, midterm kNN 0.05.

| Test (2014–21) | Phase I | Phase II | Phase III |
|---|---|---|---|
| Mean P(success): final / midterm / HINT | 0.585 / 0.614 / 0.494 | 0.523 / 0.549 / 0.545 | 0.726 / 0.758 / 0.714 |
| SD: final / midterm / HINT | 0.17 / 0.16 / 0.13 | 0.19 / 0.18 / 0.15 | 0.18 / 0.15 / 0.19 |
| Spearman final vs midterm | 0.93 | 0.93 | 0.94 |
| Spearman final vs HINT (midterm vs HINT) | 0.49 (0.55) | 0.62 (0.67) | 0.69 (0.74) |
| Train+val / 2012–13 success rate | 0.57 / 0.66 | 0.48 / 0.63 | 0.65 / 0.90 |

- The final model ranks test trials much like the midterm (ρ ≈ 0.93) but spreads them more (higher SD), and it moves *further* from HINT's ranking.
- **Level caveat (worth a sentence in the report).** The final model's mean predicted success on test is ~0.03 below the midterm's in every phase.
  - Part of this comes from a smaller stacker year slope when fit on train + val: I / II / III 0.00 / −0.02 / 0.24, vs the midterm's 0.08 / 0.01 / 0.29.
  - Why: the new base models' out-of-fold predictions already follow the in-sample rise in success rates (era-local track-record and similar-trial signals), so less of the trend goes to the explicit year term. On test, every base model's mean reverts toward the all-years average.
  - The ≤2009 → 2010–13 holdout showed no level problem: final means were within 0.025 of the actual rates, and closer than the midterm in Phases I and II. But test runs 1–8 years past the data.
  - Kaggle showed that the midterm's higher level helped (0.59274 with the year trend vs 0.59799 without).
- **Diagnostic file `outputs/part2_final_submission_alt_midterm_level.csv`**: the same ranking, with each phase's mean shifted by one logit offset (+0.14 / +0.12 / +0.20) to the submitted midterm's level.
  If a second submission is available, scoring both separates the **ranking gain** from the **level (calibration-in-the-large) effect** on the real test period.
  That ties directly to the HINT argument in §4(c). The main submission is the pre-specified model.

| Model | Kaggle log loss (public LB) |
|---|---|
| Pretrained HINT (Part 1) | 0.61076 |
| Midterm Part 2 final model | 0.59274 |
| **Final model** (`part2_final_submission.csv`) | **0.58143** |
| Final model, midterm level (diagnostic, optional) | not submitted |

- **−0.0113 vs the midterm and −0.0293 vs HINT.**
- The midterm and final scores come from the same Part 2 competition, so they are scored on the same public half of the test set and compare directly.
  HINT was scored in the Part 1 competition; its public half may differ, so treat that gap as approximate.
- The Kaggle gain (−0.011) is close to, and slightly smaller than, the CV (−0.014) and temporal-holdout (−0.015) gains.
  A small shortfall is expected: test runs further into the future, and the final model's level on test is lower (see the caveat above).

### 3.9 Temporal holdout (`p2f_temporal_holdout.csv`)
Same proxy as the midterm: fit everything on train + val trials that started ≤2009 (6,760 trials); the stacker is fit on 5-fold grouped OOF predictions inside that part, with start year capped at 2009; predict the 2,290 trials from 2010–13.
Actual success rate 2010–13: 0.646 / 0.567 / 0.774.

| Model | LL | ROC-AUC | LL I / II / III | Mean P(success) I / II / III |
|---|---|---|---|---|
| Midterm stack | 0.5600 | 0.713 | 0.612 / 0.600 / 0.468 | 0.678 / 0.593 / 0.769 |
| + CatBoost (midterm inputs) | 0.5568 | 0.718 | 0.604 / 0.598 / 0.468 | |
| + two-part CatBoost (midterm inputs) | 0.5547 | 0.722 | 0.601 / 0.597 / 0.466 | |
| **Final model** | **0.5454** | **0.733** | **0.594 / 0.586 / 0.456** | 0.670 / 0.581 / 0.759 |
| final, unconstrained stacker | 0.5449 | 0.734 | 0.593 / 0.586 / 0.456 | |
| best single base (two-part CatBoost + PubMedBERT) | 0.5494 | 0.730 | 0.589 / 0.594 / 0.465 | |

- **The gain survives the time shift.** −0.0146 log loss and +0.020 AUC, the same size as in CV (−0.0143). Every phase improves (I −0.018, II −0.014, III −0.012).
- Each ingredient helps on its own here too: CatBoost −0.003, two-part CatBoost −0.005, the full final stack −0.015.
- The final model is calibrated in the large under the shift: mean predictions are within 0.025 of the actual rates, closer than the midterm's in Phases I and II.
- The midterm notebook's own holdout gave 0.558 for the same stack; our re-fit gives 0.560 (library versions).

---

## 4. Comparative analysis (spec (a), (b), (c))

**(a) Limitations of the midterm model that motivated the changes**
1. **Text as bags of words.** TF-IDF cannot tell that "hepatic impairment" and "ALT > 3× ULN" are about the same thing, or that two trials with different wording have the same design.
   - The midterm's text learners were its weakest (per-phase LR CV LL 0.604; TF-IDF kNN 0.623).
   - Part 1 Q1 noted that this is exactly where HINT differs (BioBERT criteria embeddings).
   - → frozen biomedical sentence embeddings.
2. **Track record only by exact identity.** `hist` / `tani` were the most useful midterm features (removing `hist` cost 0.033 CV AUC), but they need an exact drug, disease, ICD or target match.
   54% of rows have no matched drug, so they get only shrunk priors.
   → `eknn`: outcomes of the most *similar* past trials in embedding space.
3. **One target for two failure processes.** 42% of failures are early stops (59% in Phase I), with different drivers and time trends.
   The midterm trained one classifier on the mixed label and never used the 1,503 stopping-reason labels in train.
   → the two-part model and the multi-task MLP use them as **training targets only**.
4. **Calibrated, but limited ranking.** Part 1 Q4 showed the midterm was already well calibrated (mean prediction within 0.01 of the actual rate; ECE 0.04–0.09), so the remaining loss is in ranking (AUC 0.76).
   The gains had to come from new information and better learners, not recalibration.
5. **A weak tree learner and an unconstrained stacker.** CatBoost beats sklearn HGB on identical inputs by 0.007 CV LL.
   An unconstrained meta-learner gives negative weights once the stack contains correlated models, so we constrain the weights to be ≥ 0.

**(b) Predictive and structural gains**
- **Predictive:**
  - Cross-fitted CV LL 0.5855 → **0.5712** (−0.014; 5/5 folds); val 0.570 → **0.561** (0.568 → 0.561 vs the Part 1 predictions).
  - ROC-AUC CV 0.739 → **0.756**; failure-positive PR-AUC val 0.688 → **0.705**.
  - The largest gains are in Phases I and II, and in CV also Phase III.
  - Temporal holdout (≤2009 → 2010–13): 0.560 → **0.545**, AUC 0.713 → 0.733, better in every phase. Kaggle (public LB): 0.59274 → **0.58143**.
- **Structural:**
  - The model now explains *how* a trial is expected to fail. It outputs P(stopped) (val AUC 0.75) and P(success | completed) as well as P(success); the midterm could not separate the two.
  - The new bases carry the stack (weights 0.35 / 0.21 / 0.18 / 0.16; the midterm bases add little once these are present).
  - The non-negative stacker keeps it a convex-style combination: interpretable, and safer under drift.
  - Everything learned from labels (hist, tani, eknn, the stacker) is still out-of-fold and grouped by trial, so there is no leakage from the richer inputs.

**(c) Why the final model outperforms HINT (Kaggle 0.611; midterm 0.593; final 0.581)**

*Theory:*
1. **Same signal, lower variance.** HINT learns its BioBERT/MPNN/GRAM encoders and a 13-node interaction graph end-to-end, one model per phase, on a few thousand trials per phase.
   That is a high-variance estimator for this sample size.
   We use the same kind of knowledge (pretrained text embeddings) *frozen*, feed it to strongly regularised learners, and average them by stacking. This sits at a much better point of the bias–variance trade-off, and stacking further reduces variance (Wolpert 1992; Breiman 1996).
2. **Pooled phases.** HINT trains separate per-phase networks. Our learners pool all phases with phase intercepts, so Phase I (1.2k trials) borrows strength from Phase II.
   Part 1 found HINT's largest miss in Phase I (mean prediction 0.49 vs a recent base rate of 0.66).
3. **Time.** Success rates rise steeply with start year, and the test set is 2014–21. HINT has no time input. Our per-phase year trend (capped at 2013) tracks the drift; this was worth 0.005 Kaggle LL for the midterm.
4. **Trained and calibrated on this label distribution.** The logistic meta-learner is a Platt-style recalibration on out-of-fold predictions (ECE 0.06), while HINT was trained on its own benchmark split.
   Log loss rewards calibration directly.
5. **Extra supervision HINT does not have.** The stopping-reason labels (two-part model, auxiliary heads) and explicit track-record features (hist, tani, eknn) give signal that HINT's architecture never sees during training.

*Evidence:*
- The midterm already beat HINT by 0.018 on Kaggle (Part 1 Q2). The final model improves on the midterm in CV (−0.014), on val (−0.007 to −0.009) and on the temporal holdout (−0.015), so its expected test log loss is lower still. Kaggle confirms it: **0.58143**, 0.029 below HINT and 0.011 below the midterm.
- On test, the final model agrees with HINT's ranking even less than the midterm did (Spearman 0.49 / 0.62 / 0.69 vs 0.55 / 0.67 / 0.74).
  Its gains come from signals HINT does not use: the stop/complete structure, time, track record and similar-trial outcomes. HINT's Phase I mean (0.49) remains far below every recent base rate, while the final model's is 0.585.
- Frozen text embeddings help every learner, and a general-domain encoder helps almost as much as a biomedical one. So the gain comes from adding semantic text features to well-regularised learners, not from a special encoder.
  HINT already has semantic text features (BioBERT), so its deficit cannot be about what it encodes. It points to how HINT is trained and combined: per-phase end-to-end training, no time trend, no calibration on this distribution.

---

## 5. Ranked insights for the discussion
1. **Frozen sentence embeddings were the biggest lever** (−0.010 to −0.012 CV LL for the stack; they help every learner). A biomedical encoder was only marginally better than a general-domain one in CV, and not on val.
2. **Modelling the two failure processes separately helps every learner**, most in Phase I, and gives an interpretable P(stopped) for free. Stopping labels are useful as targets even though they are unavailable at test time.
3. **A better learner on the same features (CatBoost) is worth as much as some new features.**
4. **The gain is in ranking, not calibration or thresholded decisions.** Errors at 0.5 by stopping reason barely move, and efficacy failures stay unpredictable (70% error).
5. **Validation noise is large** (bootstrap CI ±0.01 LL on 1,013 trials). Grouped CV on 8k trials and a temporal holdout are needed to trust a 0.01 improvement.

## 6. Negative results and limitations (worth one paragraph)
- Biomedical vs general-domain encoder: little difference (PubMedBERT ahead by 0.001–0.005 CV, MiniLM ahead on val). A factorised two-part MLP: no gain over multi-task heads. Per-phase stacker weights: no gain. The stacker's C: no effect.
- The multi-task MLP's advantage over single-task disappears inside the final stack. The LR base and the 5 midterm bases are redundant in the final stack.
- The year trend is ambiguous on val (helps CV, hurts val by 0.001). It is kept for the documented time shift.
- **Test-period level** (§3.8): the final model predicts ~0.03 lower mean success on test than the midterm. The temporal holdout says its level is right one to four years ahead, but test reaches eight years ahead. The diagnostic submission measures the effect.
- The final model was selected among ~15 stacks on CV LL, so its CV number is slightly optimistic. The spread among candidates (±0.002) is small relative to the gain.
- No fine-tuning of the language model: CPU only (8 GB, no GPU). Fine-tuning PubMedBERT on our labels might help further, but would be high-variance at this data size.
- The val predictions are slightly worse with the re-fit midterm (0.570) than in Part 1 (0.568) because of library versions. Both comparisons are reported.

## Reproducibility
- **Step 2 ends with a refit check.** The four new final-stack models and the midterm HGB are refit from scratch on the val split. They reproduce the cached predictions exactly (max difference 0.0).
- **Embedding bug, found and fixed while moving the code into notebooks.**
  - The embedding step sorted unique strings by length only. Ties came out in Python's set order, which differs between processes, and the MiniLM run had been resumed from checkpoints in a new process.
  - Result: most MiniLM vectors were attached to the wrong string of the same length. A fresh re-encoding of 440 sampled strings gave cosine as low as −0.10 with the stored vectors.
  - Fix: a deterministic order (length, then alphabetical). MiniLM was then recomputed and every MiniLM model refit; the recomputed file matches a fresh encoding (cosine 1.00000).
  - The PubMedBERT file matched a fresh re-encoding exactly, so **the final model, its predictions and the Kaggle score are unaffected.**
  - The MiniLM-based conclusions changed (§3.2): MiniLM was not useless, it helps almost as much as PubMedBERT.
  - The LR and MLP settings had been tuned on the corrupted MiniLM inputs (val + 2 CV folds) and were kept without re-tuning (§2).

## Suggested figures for the report (6-page limit)
- `p2f_fig3_stack_ladder.png`: must-have (the ablation story in one figure).
- `p2f_fig2_representation.png`: must-have (none vs MiniLM vs PubMedBERT: embeddings help, encoder choice matters little).
- `p2f_fig4_error_by_reason.png`: the required stopping-reason analysis.
- `p2f_fig1_failure_modes.png`: motivation for the two-part model (optional if space is tight).
- `p2f_fig6_test_predictions.png`: test predictions vs HINT / midterm / base rates (optional).
- `p2f_fig5_mlp_aux_sweep.png`: appendix only.

## References (Part 2)
- Fu et al. 2022, HINT, *Patterns* 3(4):100445.
- Gu et al. 2021, PubMedBERT (domain-specific pretraining for biomedical NLP), *ACM HEALTH* 3(1).
- Reimers & Gurevych 2019, Sentence-BERT, EMNLP.
- Wang et al. 2020, MiniLM, NeurIPS.
- Prokhorenkova et al. 2018, CatBoost, NeurIPS.
- Wolpert 1992, stacked generalization.
- Breiman 1996, stacked regressions (non-negative weights), *Machine Learning* 24.
- Caruana 1997, multitask learning, *Machine Learning* 28.
- Cragg 1971 and Mullahy 1986: two-part / hurdle models.
- Platt 1999.
- Wilson 1927.
- Brier 1950.
- Guo et al. 2017 (ECE).
- Paszke et al. 2019 (PyTorch).
- Pedregosa et al. 2011 (scikit-learn).
