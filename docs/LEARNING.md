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
