# Learning notes

Plain-language notes written after each milestone, so the project can be explained in an interview.

## Part 1 - data pipeline and a CTC decoder (v0.1.0)

### What is being decoded?
A person with a spinal-cord injury (called "T5" in the paper) cannot move his hand, but when he *attempts* to
write a letter with an imaginary pen, his motor cortex still produces the activity that would drive the hand.
Two 96-electrode silicon "Utah arrays" sit in the hand area of his motor cortex, so we record 192 channels.

### Intracortical arrays and threshold crossings
Each electrode picks up the voltage near a few neurons. Instead of sorting individual neurons, the dataset
uses **threshold crossings**: every time the voltage drops below -3.5 x its RMS noise level, that counts as one
"spike-like event". We count them in **10 ms bins**, giving a table of integers: time steps x 192 channels.
It is cheap, robust and works about as well as sorted neurons for decoding.

### From activity to text: why CTC?
We know the *sentence* the participant tried to write, but not *when* each letter started. The original
authors solved this in several steps (time-warp the data, align each letter with a hidden Markov model, then
train a network on those aligned labels). **CTC (connectionist temporal classification)** removes the
alignment step: the network outputs a probability over the alphabet **plus a blank symbol** at every time step,
and the loss sums the probability of *every* alignment that collapses to the correct sentence (merge repeated
symbols, then drop blanks). So `--aa-b-` and `a-b---` both mean "ab". Training only needs (neural data,
sentence) pairs.

### Greedy decoding
Take the most likely symbol at each step, collapse repeats, remove blanks. Fast, no language knowledge.

### CER and WER
Character / word error rate = (substitutions + insertions + deletions) / number of reference characters
(words). I compute them over the whole test set (total errors / total reference length). Periods are
ignored, as the original authors did.

### What I found while building it
* Training CTC on these long recordings (median ~38 s for ~44 characters) is hard: with strong noise
  augmentation from the start the network stays stuck predicting only blanks. A short augmentation-free phase
  (or a ramp-up of the augmentation strength) lets it find the alignment first.

* The same config run twice gave validation CER differing by ~1.4 points. A single run is not a result;
  multiple seeds (and honest intervals) are.
* HeldOutBlocks is harder than HeldOutTrials for every model, matching the idea that activity drifts, so later
  blocks look less like earlier ones.

### Interview questions
1. **Why use CTC instead of aligning letters first?** CTC marginalises over all alignments, so it needs only
   sentence-level labels; the price is that it can be slow to start learning and assumes the output is
   no longer than the input.
2. **What is a threshold crossing and why use it instead of sorted spikes?** A count of voltage excursions
   below a noise-relative threshold per time bin. It avoids spike sorting, which is unstable across days, and
   keeps most of the decodable information.
3. **Why do you evaluate on the authors' HeldOutBlocks partition?** Test sentences come from later blocks of
   the same day, so the decoder cannot just memorise neighbouring-in-time trials; it is the harder, more
   realistic split because neural activity drifts over time.

## Part 2 - language-model decoding and comparison with the paper (v0.2.0)

### Why a language model helps
The neural decoder only sees brain activity, so it confuses similar-looking handwriting ("m" and "n"). A **language
model (LM)** knows which letter sequences are likely English ("what your country" is far more likely than "mot
your counthy"). Combining the two is like autocorrect while typing.

### Character n-gram LM
It estimates P(next character | previous n-1 characters) by counting n-grams in a large text. I count 6-grams over
150 million characters of Wikipedia text (WikiText-103), with **absolute-discount interpolation**: if a long
context was never seen, back off to a shorter one. Perplexity per character on the participant's training
sentences was about 4.3 (vs about 5.9 for a 4-gram); order 6 and 8 were equal, so I used 6.

### CTC prefix beam search with an LM
Greedy decoding keeps one path. Beam search keeps the best K (here 16) *prefixes*, summing over all alignments
that give the same text. Whenever a prefix gets a new character, its score gets
`lm_weight * log P_LM(char | prefix) + insertion_bonus`. The bonus offsets the LM's tendency to prefer short
outputs. Both numbers were chosen on validation sentences, then frozen before looking at test.

### Raw versus LM-assisted
The two are always reported separately: LM-assisted numbers mix neural evidence with outside knowledge of English,
so they should not be compared with a raw decoder's accuracy.

### What I found
* The LM roughly halves the character error (12.8% to 5.7% causal; 9.3% to 3.9% bidirectional on HeldOutBlocks).
* Plain beam search without an LM is no better than greedy: the gain comes from the LM.
* A fairly crude character LM still fails sometimes ("serend" for "friend"); it cannot fix errors that look
  like another plausible word.

### Interview questions
1. **Why report raw and LM-assisted accuracy separately?** The LM injects prior knowledge of language; mixing it in
   hides how good the neural decoder is and makes comparisons with systems using different LMs meaningless.
2. **What does beam search add over greedy decoding for CTC?** It sums probabilities over alignments of the same text
   and lets an LM reweight hypotheses; greedy takes the single best path per step and can't use the LM.
3. **How did you avoid tuning the LM on the test set?** I swept LM weight and insertion bonus on validation
   log-probabilities, picked one setting, saved the test log-probabilities separately, and applied the fixed setting once.

## Part 3 - Cross-day stability and ablations (v0.3.0)

### Why the signal drifts
Electrodes shift slightly, neurons come and go, and the tissue responds over days. The same attempted letter
therefore produces different firing patterns from one day to the next. A network trained on early days sees "new"
input later, and error grows with the gap (here 8% CER at +2 days, 40-70% at +1 month).

### Fixes, and what data each needs
* **Input normalisation** subtracts the new day's (or block's) mean and rescales by its spread. It uses only
  *unlabeled* neural data from the new day, so it needs no recalibration session with known text.
* **A per-day input layer** is a small linear map in front of the shared network, one per day, starting as the
  identity. Fitting it requires *labeled* sentences from that day (I used 20), so it costs the user a calibration
  session. With only 20 sentences it was unreliable in my runs: it helped on some days and hurt on others.

### Ablations
Augmentation helped slightly; 20 ms bins beat 10 ms; 128 hidden units was worse than 256, and 512 was no better.
Single-seed runs differ by about 1 CER point just from GPU non-determinism, so I only trust larger gaps.

### Interview questions
1. **What is non-stationarity in a BCI and how did you measure it?** The mapping from neural activity to intent
   changes over days. I trained on the first three sessions and plotted test CER against days since training.
2. **Which stabilisation methods need labeled data?** Per-day input layers (recalibration) do; per-session or
   per-block normalisation does not, as it only uses unlabeled statistics of the new day.
3. **Why be careful with the day-layer result?** It was fitted on 20 sentences with 36k weights, one seed and 7
   test sessions, so noise and overfitting can explain the mixed outcome; I did not tune it on the test days.
