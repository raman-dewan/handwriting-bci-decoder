| run | bin_size | stride | step_ms | hidden | augmentation | params | val_cer | test_cer | test_wer |
|---|---|---|---|---|---|---|---|---|---|
| base (mean of 3 seeds) | 2 | 4 | 80 | 256 | yes | 1190944 | 9.1 | 12.8 | 43.7 |
| abl_bin1 | 1 | 8 | 80 | 256 | yes | 1780768 | 12.7 | 18.0 | 55.3 |
| abl_bin4 | 4 | 2 | 80 | 256 | yes | 896032 | 10.6 | 14.0 | 47.0 |
| abl_h128 | 2 | 4 | 80 | 128 | yes | 448032 | 11.3 | 15.1 | 51.2 |
| abl_h512 | 2 | 4 | 80 | 512 | yes | 3561504 | 9.7 | 13.5 | 46.0 |
| abl_noaug | 2 | 4 | 80 | 256 | no | 1190944 | 10.4 | 13.7 | 48.8 |
