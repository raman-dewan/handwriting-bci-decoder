| model | decoder | seeds | CER % | WER % |
|---|---|---|---|---|
| base_blocks | greedy | 3 | 12.8 +- 0.2 | 43.7 +- 1.1 |
| base_blocks | beam (no LM) | 3 | 12.9 +- 0.1 | 43.6 +- 0.8 |
| base_blocks | beam + LM | 3 | 5.7 +- 0.1 | 14.8 +- 0.4 |
| bidir_blocks | greedy | 3 | 9.3 +- 0.8 | 32.2 +- 2.1 |
| bidir_blocks | beam (no LM) | 3 | 9.4 +- 0.8 | 31.9 +- 2.2 |
| bidir_blocks | beam + LM | 3 | 3.9 +- 0.4 | 10.2 +- 1.0 |
| base_trials | greedy | 1 | 8.2 (1 seed) | 34.2 (1 seed) |
| base_trials | beam (no LM) | 1 | 8.1 (1 seed) | 33.8 (1 seed) |
| base_trials | beam + LM | 1 | 2.6 (1 seed) | 8.8 (1 seed) |
| bidir_trials | greedy | 1 | 4.5 (1 seed) | 20.3 (1 seed) |
| bidir_trials | beam (no LM) | 1 | 4.4 (1 seed) | 19.8 (1 seed) |
| bidir_trials | beam + LM | 1 | 1.0 (1 seed) | 4.4 (1 seed) |
