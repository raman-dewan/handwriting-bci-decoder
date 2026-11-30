# handwriting-bci-decoder

[![CI](https://github.com/raman-dewan/handwriting-bci-decoder/actions/workflows/ci.yml/badge.svg)](https://github.com/raman-dewan/handwriting-bci-decoder/actions/workflows/ci.yml)

Decoding attempted handwriting from motor-cortex activity into text, re-implemented in PyTorch with
end-to-end CTC training on whole sentences. Data: Willett et al. (2021). **Status: v0.1.0** - data pipeline,
CTC decoder, greedy decoding. Language-model decoding, cross-day stability and the demo come in later releases.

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

## What is implemented (v0.1.0)
* `hwbci.data` loads `sentences.mat` for every session; `hwbci.normalize` offers `global`, `session`, `block` modes.
* `hwbci.model.CTCDecoder`: Gaussian smoothing, bin-stacking, GRU stack (causal or bidirectional), CTC head.
  Optional per-day input layer (used in the stability experiment).
* Augmentation of the types the authors describe: white noise, constant per-channel offset, random-walk drift.
* Evaluation on the authors' two official partitions, **HeldOutBlocks** (later blocks held out; harder) and
  **HeldOutTrials** (random sentences held out). Test sentences are touched only by runs marked `final: true`.
* Greedy CTC decoding, corpus-level CER / WER (periods ignored, as in the original), bootstrap intervals.

## Results (v0.1.0, raw greedy decoding, no language model)
Single training seed each (seed 0); see the caveat below.

| model | partition | test sentences | params | CER % (95% CI) | WER % (95% CI) |
|---|---|---|---|---|---|
| causal GRU (2x256) | HeldOutBlocks | 228 | 1.19 M | 12.7 (11.7-13.8) | 42.5 (40.0-44.9) |
| bidirectional GRU (2x256) | HeldOutBlocks | 228 | 2.78 M | 10.3 (9.5-11.1) | 34.6 (32.4-36.5) |
| causal GRU (2x256) | HeldOutTrials | 63 | 1.19 M | 8.2 (6.6-9.7) | 34.2 (29.0-39.4) |
| bidirectional GRU (2x256) | HeldOutTrials | 63 | 2.78 M | 4.5 (3.8-5.3) | 20.3 (16.7-24.0) |

Intervals resample test *sentences*; they do not capture training-seed variance.

**Comparison with the paper (context only, conditions differ).** The paper reports 94.1% raw online character
accuracy (about 5.9% CER) while the participant was being decoded in real time, and over 99% offline with an
autocorrect step. My raw decoder is **worse than the paper's raw online number** on the harder HeldOutBlocks
partition (12.7% causal / 10.3% bidirectional CER) and closer on the easier HeldOutTrials partition. Differences:
the paper's online figure is from different sentences recorded with the real-time decoder, the original
pipeline uses HMM-aligned labels, synthetic-sentence augmentation, far longer training (100k batches) and
single-letter data for normalisation; mine trains 4,000 steps on sentences only.

![training curves](figures/training_curves.png)
![per-session CER](figures/per_session_cer.png)

**Honest caveats**
* One seed. Re-running the *same* config changed validation CER by about 1-1.5 points (e.g. 5.7% vs 7.1% for
  the bidirectional model), because cuDNN GRU training is not bit-deterministic. Treat differences below ~1.5
  CER points as noise. More seeds follow in v0.2.0.
* Hyper-parameters were chosen using validation data only (`results/tuning_val.csv`). Before I added the
  `final: true` gate, tuning runs also computed test metrics, and I saw the test numbers of two of them
  (the causal and bidirectional configs that became the final ones). The choice of those configs rested on
  validation CER, but readers should know the test set was not perfectly untouched during development.
* Training is fragile: with strong augmentation from step 0 the model stays stuck outputting blanks
  (`results/tuning_val.csv`: `first_try`, `tune_b`, `tune_c`). Ramping the augmentation up over the first 1500
  steps fixed it.

## Reproduce
```bash
conda env create -f environment.yml      # if pip runs out of space in /tmp:  TMPDIR=~/tmp conda env create ...
conda activate hwbci
python scripts/download_data.py --extract            # 1.4 GB from Zenodo, checksum verified
python scripts/train.py --config configs/base.yaml --set name=base_blocks final=true
python scripts/summarize.py && python scripts/make_figures.py
pytest && ruff check .                                # tests need no data
```
`configs/offline_bidir.yaml` is the bidirectional variant. Logs: `results/runs/<name>/`.

## License
MIT (code). The dataset is CC0 and is not redistributed. Author: Ramandeep Dewan.
