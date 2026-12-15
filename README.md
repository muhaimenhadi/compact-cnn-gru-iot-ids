# Compact CNN-GRU for IoT Intrusion Detection

Code and recorded experimental results for binary IoT intrusion detection on TON_IoT, Edge-IIoTset and RT-IoT2022.

## Configurations

| Display name | Implementation |
| --- | --- |
| CNN-GRU | 16-unit GRU after the fourth convolution |
| CNN-LSTM (Same Position) | 16-unit LSTM replacing the GRU at the same location |
| CNN-LSTM (Late Placement) | 16-unit LSTM after the sixth convolution |
| CNN-only | Convolutional pipeline without recurrence |

The existing `cnn_lstm` identifier in the original scripts denotes Late Placement. The `cnn_lstm` identifier inside the outputs of `SamePositionLSTM.py` denotes Same Position. The combined result files use `same` for the new architecture, avoiding ambiguity.

## Environment and data

The experiments used Python 3.10.22 and TensorFlow 2.10.1 on an Intel Core i7-8550U laptop CPU. Create the environment with `conda env create -f environment.yml`, then run `conda activate edge-iot`.

Place the original CSV files `train_test_network.csv`, `ML-EdgeIIoT-dataset.csv` and `RT_IOT2022` in the working data directory. The last filename contains CSV data without an extension. Dataset sources are TON_IoT, Edge-IIoTset and [RT-IoT2022](https://doi.org/10.24432/C5P338). Raw datasets and trained weights are not redistributed here.

## Original configurations

```bash
python prepare-data.py --data-dir . --output-dir prepared_corrected_grouped --split-mode grouped --split-seed 31415
python train-matched.py --data-dir prepared_corrected_grouped --output-dir results_matched --datasets ton_iot edge_iiot --variants cnn_gru cnn_lstm cnn --seeds 7 42 123 2024 --epochs 100 --patience 10 --batch-size 1024 --cpu
python external-evaluation.py . outputs/rt2022
```

## Same-position experiments

Run from the repository root after preparing the grouped datasets:

```bash
python SamePositionLSTM.py --project . --check
python SamePositionLSTM.py --project .
```

For a separate data directory, pass its path to `--project`. This directory must contain the raw source and target CSV files and `prepared_corrected_grouped`. The code files are located relative to the script, not relative to a private computer directory. The archived external source split is included under `evidence/source-split`; an alternative archive can be selected with `--archive`.

The runner trains eight same-position primary models, collects initial CPU measurements, repeats CPU profiling three times per checkpoint, and trains four source models for external evaluation. Target RT-IoT2022 records are used for scoring only. Training seeds are 7, 42, 123 and 2024. It writes progress to `execution.log` and stage state to `status.json` in a timestamped output directory.

To continue after all eight primary checkpoints have been saved:

```bash
python SamePositionLSTM.py --project . --resume path/to/SamePositionResults_directory
```

Completed primary runs, repeated profile files and completed external seeds are reused. An interrupted external seed that has not reached its stopping criterion is trained again from its fixed seed; this is not an optimizer-state continuation.

To derive validation-calibrated operating points and attack-family results from the saved same-position models:

```bash
python summarize-same-position.py --project . --results path/to/SamePositionResults_directory
```

## Additional controls and feature order

```bash
python CrossDatasetControls.py --project . --archive evidence/source-split
python feature-order-experiment.py --project .
```

`CrossDatasetControls.py` fits the depth-10 decision tree and width-matched CNN using the archived source split. The archived feature-order experiment includes the original recurrent configurations and nonrecurrent controls. Same-position LSTM permutation runs were not performed.

## Recorded results

`results/primary-results.csv` contains the four-seed primary results for all four neural configurations. `results/external-results.csv` contains all external models, cohorts and thresholds; `results/same-position/` contains the detailed added experiments, validation operating points and CPU measurements. `evidence/` retains original supporting records and feature-order scores.

The primary same-position baseline isolates the recurrent-cell replacement. Parameter reductions for CNN-GRU are 4.20% and 4.31%, and affine MAC reductions are 5.99% and 5.92% on TON_IoT and Edge-IIoTset. Larger reductions relative to Late Placement are a separate architecture comparison.

External thresholds are calibrated on source validation data. A 1% source-validation ceiling does not imply 1% FPR on the target dataset. Of 123,117 external records, 102,769 share an unscaled six-feature vector with source training; unseen-input results must be considered separately. Recorded measurements are laptop CPU results. No edge-device or energy measurements are claimed.
