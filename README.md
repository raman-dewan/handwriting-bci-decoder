![demo](figures/demo.gif)

*A held-out test sentence replayed with the causal raw greedy decoder (no language model): neural activity
(10 ms threshold-crossing counts, 192 channels, binned to 80 ms) beside the decoded text and the true sentence.
The decoder makes an error here (a spurious leading "i"); the example was picked by length, not by accuracy.*

Decoding attempted handwriting from motor-cortex activity into text, re-implemented in PyTorch with end-to-end
CTC training on whole sentences, character n-gram language-model decoding, and a cross-day stability study.
**Status: v1.0.0.**

## Motivation
People with paralysis can lose the ability to speak or write. Willett et al. (2021) showed that a participant could
"handwrite" in imagination and have the motor-cortex activity decoded to text far faster than with cursor-based
typing. I wanted to rebuild such a decoder from the paper and the public data, ask how close a simple end-to-end CTC
model gets to the paper's accuracy, and measure the practical problem for real use: neural recordings drift across
days.

## Data (please read)
* **Willett, F. R., Avansino, D. T., Hochberg, L. R., Henderson, J. M. & Shenoy, K. V. (2021).**
  *High-performance brain-to-text communication via handwriting.* Nature 593, 249-253.
* **Dataset:** "Data from: High-performance brain-to-text communication via handwriting", Dryad,
  [doi:10.5061/dryad.wh70rxwmv](https://doi.org/10.5061/dryad.wh70rxwmv) (mirror:
  [Zenodo 4695519](https://zenodo.org/records/4695519)), **CC0**. Not included in this repository.
* The recordings come from a clinical-trial participant (called "T5") with a spinal-cord injury who attempted
  to handwrite sentences. The data are de-identified; this project makes no attempt to identify anyone and the
  results are not medical claims.
* Features: 10 ms bins of threshold crossings (-3.5 x RMS) from two 96-channel Utah arrays (192 channels),
  10 sentence sessions from 2019-05-08 to 2020-01-15, 967 sentences after the authors' exclusions.
* The authors' code is under a Stanford non-commercial license, so **none of it is used here**; it was read only
  to confirm preprocessing facts. Everything in `src/` is written from the dataset readme and the paper.

## Methods
* **Input:** per-session / per-block z-scored 10 ms spike-count features (192 channels), Gaussian smoothing,
  averaging over `bin_size` bins and stacking `stride` bins (80 ms model steps by default).
* **Model:** 2-layer GRU (256 units; causal for "online-like", bidirectional for offline) -> linear -> 31 symbols +
  CTC blank. Trained end-to-end with CTC loss on whole sentences; AdamW + one-cycle schedule; augmentation
  (white noise, per-channel offset, random-walk drift) with a warm-up ramp.
* **Decoding:** greedy CTC; CTC prefix beam search; beam search with a character 6-gram LM (WikiText-103) tuned on
  validation. Raw and LM-assisted numbers are always reported separately.
* **Metrics:** corpus-level CER/WER (periods ignored), bootstrap 95% intervals over test sentences, official
  partitions HeldOutBlocks / HeldOutTrials.
* **Stability:** train on the first 3 sessions, evaluate later sessions by date; compare no adaptation,
  unlabeled session/block normalisation, and a per-day input layer recalibrated with 20 labeled sentences.
* **Logging:** every run writes config, seed, git commit and metrics under `results/runs/<name>/`.

## What is implemented
* `hwbci.data` loads `sentences.mat` for every session; `hwbci.normalize` offers `global`, `session`, `block` modes.
* `hwbci.model.CTCDecoder`: Gaussian smoothing, bin-stacking, GRU stack (causal or bidirectional), CTC head.
  Optional per-day input layer (used in the stability experiment).
* Augmentation of the types the authors describe: white noise, constant per-channel offset, random-walk drift
  (ramped up over the first steps; see caveats).
* Evaluation on the authors' two official partitions, **HeldOutBlocks** (later blocks held out; harder) and
  **HeldOutTrials** (random sentences held out). Test sentences are touched only by runs marked `final: true`.
  No test sentence has identical text in its training partition (checked).
* Decoders: greedy CTC; CTC prefix beam search; beam search fused with a **character 6-gram language model**
  (`hwbci.lm`, interpolated absolute discounting) trained on 150 M characters of WikiText-103 (CC BY-SA 3.0, text
  from Wikipedia; not the dataset's sentences). The LM weight and insertion bonus were tuned on **validation**
  log-probabilities only, then fixed (weight 1.0, bonus 3.0) for every test number below.
* Corpus-level CER / WER (periods ignored, as in the original), bootstrap intervals over test sentences.

## Results (raw decoding and language-model-assisted decoding are separate rows)
Held-out **test** sentences of the authors' partitions. HeldOutBlocks: mean +- sample SD over 3 training seeds
(228 sentences). HeldOutTrials: 1 seed (63 sentences, so wide uncertainty).

| model | partition | decoder | CER % | WER % |
|---|---|---|---|---|
| causal GRU (1.19 M params) | HeldOutBlocks | greedy (raw) | 12.8 +- 0.2 | 43.7 +- 1.1 |
| causal GRU | HeldOutBlocks | beam, no LM (raw) | 12.9 +- 0.1 | 43.6 +- 0.8 |
| causal GRU | HeldOutBlocks | beam + char 6-gram LM | 5.7 +- 0.1 | 14.8 +- 0.4 |
| bidirectional GRU (2.78 M) | HeldOutBlocks | greedy (raw) | 9.3 +- 0.8 | 32.2 +- 2.1 |
| bidirectional GRU | HeldOutBlocks | beam, no LM (raw) | 9.4 +- 0.8 | 31.9 +- 2.2 |
| bidirectional GRU | HeldOutBlocks | beam + char 6-gram LM | 3.9 +- 0.4 | 10.2 +- 1.0 |
| causal GRU | HeldOutTrials | greedy (raw) | 8.2 | 34.2 |
| causal GRU | HeldOutTrials | beam + char 6-gram LM | 2.6 | 8.8 |
| bidirectional GRU | HeldOutTrials | greedy (raw) | 4.5 | 20.3 |
| bidirectional GRU | HeldOutTrials | beam + char 6-gram LM | 1.0 | 4.4 |

Per-run numbers with bootstrap intervals: `results/summary.csv`; tuning history: `results/tuning_val.csv`,
`results/lm_decoding/tune_val*.csv`.

Examples (bidirectional model, HeldOutBlocks; the LM does not always help - see the first):

| reference | raw greedy | + language model |
|---|---|---|
| i heard my friend is going into town today | i heard myffrdend is going into town toda? | i heard my serend is going into town toda~ |
| ask not what your country can do for you | ask mot what your counthy ea do fon youv? | ask not what your counthy ca do for you? |

**Comparison with the paper (context only; conditions differ).** The paper reports 94.1% raw online character
accuracy (about 5.9% CER) while the participant was being decoded in real time, and over 99% accuracy offline with
autocorrect (below 1% CER). Under my conditions:

* **Raw decoding is worse than the paper's raw online number** on the harder HeldOutBlocks partition (12.8%
  causal, 9.3% bidirectional CER) and on the easier HeldOutTrials partition for the causal model (8.2%); only the
  bidirectional model on HeldOutTrials (4.5%, one seed) is below it.
* **With a language model** my bidirectional model reaches 1.0% CER (about 99% accuracy; one seed, 63 sentences) on
  HeldOutTrials and 3.9% on HeldOutBlocks, so I do **not** reproduce "over 99%" on the harder partition.
* The numbers are not like-for-like: the paper's online figure is from different sentences recorded with the
  real-time decoder (and a causal network); their offline result used a bigram LM over a large vocabulary plus GPT-2
  rescoring and a differently aligned training pipeline (HMM labels, synthetic sentences, 100k batches, single-letter
  data for normalisation). Mine trains 4,000 steps on sentences only, and my "autocorrect" is a character n-gram.

![LM weight](figures/lm_weight.png)
![training curves](figures/training_curves.png)
![per-session CER](figures/per_session_cer.png)

**Honest caveats**
* Seeds matter. Re-running the *same* config changed validation CER by about 1-1.5 points, because cuDNN GRU
  training is not bit-deterministic. HeldOutBlocks numbers use 3 seeds; HeldOutTrials uses 1 (sentences: 63).
* Early development numbers mentioned earlier (v0.1.0) were seed 0 only; the table above supersedes them.
* Hyper-parameters were chosen using validation data only (`results/tuning_val.csv`). Before I added the
  `final: true` gate, tuning runs also computed test metrics, and I saw the test numbers of two of them
  (the causal and bidirectional configs that became the final ones). The choice of those configs rested on
  validation CER, but readers should know the test set was not perfectly untouched during development.
* Training is fragile: with strong augmentation from step 0 the model stays stuck outputting blanks
  (`results/tuning_val.csv`: `first_try`, `tune_b`, `tune_c`). Ramping the augmentation up over the first 1500
  steps fixed it.

## Cross-day stability (extension 2)
Train on the **first 3 sentence sessions** (2019-05-08, 11-25, 12-09; bidirectional GRU, global normalisation,
5,000 steps, seed 0), then decode every later session without further training of the main network. Greedy CER
with bootstrap intervals over sentences; x-axis is days since the last training session (12-09).

![stability](figures/stability.png)

| session (days since 12-09) | none | session norm | block norm | day layer | session norm + day layer |
|---|---|---|---|---|---|
| 12-11 (+2) | 7.8 | 5.0 | 4.5 | 15.7 | 12.1 |
| 12-18 (+9) | 24.3 | 14.5 | 15.6 | 36.3 | 15.5 |
| 12-20 (+11) | 39.6 | 30.5 | 29.3 | 27.7 | 29.2 |
| 01-06 (+28) | 61.4 | 48.4 | 46.1 | 53.2 | 42.4 |
| 01-08 (+30) | 71.3 | 51.7 | 50.4 | 46.4 | 42.6 |
| 01-13 (+35) | 47.2 | 37.0 | 35.7 | 39.3 | 38.9 |
| 01-15 (+37) | 45.9 | 38.8 | 36.9 | 49.7 | 47.2 |
| **needs labeled data from the new day?** | no | no (unlabeled test-day statistics) | no (unlabeled per-block means) | **yes, 20 sentences** | **yes, 20 sentences** |

What the numbers say (single training seed, one model per variant, so differences of a few points are within
noise; see the intervals in `results/stability/*.csv`):
* **Drift is large.** Raw CER climbs from 7.8% two days out to 24% at nine days and 40-70% a month later. The
  network trained on early days is not usable on later days as-is.
* **Normalising the inputs with statistics of the new day helps consistently** (about 10-20 points at the worst
  sessions) and needs no labels, only unlabeled neural data from that day (or block). It does not remove the drift;
  CER is still 35-50% a month out.
* **The per-day input layer with only 20 labeled sentences is not a reliable fix here.** It helped on some days
  (01-08, 12-20) and hurt on others (12-11, 12-18, 01-15), and a layer of 192x192 weights fitted on 20 sentences
  can overfit. Combined with session normalisation it was best on the two late-December/January sessions
  (about 42%) but worse than normalisation alone on others. I did not tune the number of calibration sentences or
  the learning rate on the later days (that would be tuning on test data), so this is a lower bound on what
  recalibration can do, not a verdict.
* **Caveats:** only 7 later sessions, one seed, and the 3 training sessions are themselves a small sample. The
  non-monotonic shape (01-13 and 01-15 better than 01-08) is real in this data; I have not tried to explain it.
  The online system in the paper was recalibrated with labeled data (and the authors' offline result trained on
  all but held-out blocks of the same days), which is a much easier setting than this one.

## Ablations (causal GRU, HeldOutBlocks, raw greedy, seed 0, test set)
Base row is the mean of 3 seeds; other rows are single runs, so differences under about 1.5 CER points are noise.

| run | bin (ms) | stride | hidden | augmentation | params | val CER % | test CER % | test WER % |
|---|---|---|---|---|---|---|---|---|
| base (3 seeds) | 20 | 4 | 256 | yes | 1.19 M | 9.1 | 12.8 | 43.7 |
| bin 10 ms | 10 | 8 | 256 | yes | 1.78 M | 12.7 | 18.0 | 55.3 |
| bin 40 ms | 40 | 2 | 256 | yes | 0.90 M | 10.6 | 14.0 | 47.0 |
| hidden 128 | 20 | 4 | 128 | yes | 0.45 M | 11.3 | 15.1 | 51.2 |
| hidden 512 | 20 | 4 | 512 | yes | 3.56 M | 9.7 | 13.5 | 46.0 |
| no augmentation | 20 | 4 | 256 | no | 1.19 M | 10.4 | 13.7 | 48.8 |

(All rows have the same 80 ms step after stacking.) Augmentation helps by about 1 point of CER and 5 of WER;
the 20 ms bin is best among those tried, 10 ms is clearly worse; a 128-unit model is worse and 512 is not better
than 256 at this training length. LM-weight ablation: see `figures/lm_weight.png` (validation).

## Reproduce
```bash
conda env create -f environment.yml      # if pip runs out of space in /tmp:  TMPDIR=~/tmp conda env create ...
conda activate hwbci
python scripts/download_data.py --extract            # 1.4 GB from Zenodo, checksum verified
python scripts/train.py --config configs/base.yaml --set name=base_blocks final=true
# language-model decoding (needs data/wikitext-103-raw-v1.zip from https://wikitext.smerity.com/)
python scripts/build_lm.py --max-chars 150000000
python scripts/decode_lm.py tune --names base_blocks --procs 3          # validation only
python scripts/decode_lm.py test --names base_blocks --lm-weight 1.0 --bonus 3.0
python scripts/stability.py --seed 0                    # cross-day experiment (~2 h on a 4 GB GPU)
bash scripts/run_ablations.sh                           # ablation runs
python scripts/summarize.py && python scripts/make_figures.py
python scripts/make_demo.py --name base_blocks --out figures/demo.gif
pytest && ruff check .                                # tests need no data
```
`configs/offline_bidir.yaml` is the bidirectional variant. Logs: `results/runs/<name>/`.

## Project structure
```
src/hwbci/      data, normalize, model, training, ctc (decoding), lm, text (CER/WER), stability, synthetic
scripts/        download_data, train, evaluate, build_lm, decode_lm, stability, summarize, make_figures, make_demo
configs/        YAML experiment configs
tests/          data-free tests (toy CTC, CER/WER by hand, synthetic neural data, stability)
results/        logged runs, summary tables, stability CSVs     figures/   plots and demo.gif
docs/LEARNING.md   plain-language notes and interview questions
```

## Limitations
* Not like-for-like with the paper: different sentences/decoding setup, no HMM labels or synthetic sentences, far
  shorter training, a character n-gram LM instead of their word LM + GPT-2 rescoring.
* HeldOutTrials results are single-seed on 63 sentences; the stability study uses one seed and 7 later sessions.
* The per-day layer was tested with only 20 labeled sentences and not tuned (to avoid tuning on test days).
* One participant; the results say nothing about other people or about real-time use.
* The development caveat about test numbers seen during early tuning is listed above.

## License
MIT (code). The dataset is CC0 and is not redistributed.

## Author
Ramandeep Dewan
