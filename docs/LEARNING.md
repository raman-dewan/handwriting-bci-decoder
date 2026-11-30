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
