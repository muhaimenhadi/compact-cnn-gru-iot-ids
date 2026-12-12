# compact-cnn-gru-iot-ids
Source code and experimental results for IoT intrusion detection using a compact CNN–GRU architecture.
Compact CNN-GRU for IoT Intrusion Detection
This repository provides the implementation and experimental results of a compact CNN-GRU model for binary intrusion detection in IoT network traffic. It includes data preparation, model training, comparative evaluation, computational complexity analysis, CPU profiling, feature-order sensitivity testing, and external evaluation.
Datasets
Download the publicly available datasets and place the following files in the repository root:
Dataset	Required filename
TON_IoT network dataset	train_test_network.csv
Edge-IIoTset machine-learning subset	ML-EdgeIIoT-dataset.csv
RT-IoT2022	RT_IOT2022


The RT-IoT2022 file must contain the original CSV data, even though its expected filename has no extension.
Environment
The experiments were conducted on Windows 10 using Python 3.10.22, TensorFlow 2.10.1, and an Intel Core i7-8550U laptop CPU.

Create the provided Conda environment:
conda env create -f environment.yml
conda activate edge-iot
Alternatively, install the dependencies in a compatible Python environment:
pip install -r requirements-lock.txt
Repository contents
File or directory	Purpose
model.py	Neural network architecture
prepare-data.py	Grouped data partitioning and preprocessing
train-matched.py	Training and matched-seed comparisons
train-original.py	Original model training implementation
collect-results.py	Detection metrics, model complexity and CPU profiling
validation-thresholds.py	Validation-based operating threshold selection
feature-order-experiment.py	Feature-order sensitivity and repeated CPU profiling
external-evaluation.py	External evaluation using RT-IoT2022
summarize-results.py	Aggregation of experimental results
evidence/	Archived metrics, split manifests, feature mappings and evaluation records


Running the experiments
Run the following commands from the repository root.
1. Data preparation
python prepare-data.py --data-dir . --output-dir prepared_corrected_grouped --split-mode grouped --split-seed 31415
2. Matched model training
python train-matched.py --data-dir prepared_corrected_grouped --output-dir results_matched --datasets ton_iot edge_iiot --variants cnn_gru cnn_lstm cnn --seeds 7 42 123 2024 --epochs 100 --patience 10 --batch-size 1024 --cpu
This produces trained checkpoints, predictions, training histories, and a results workbook.
3. Validation-based thresholds
python validation-thresholds.py . validation-thresholds.csv
4. Feature-order sensitivity
python feature-order-experiment.py --project .
5. External evaluation
Create the outputs directory if needed, then run:
mkdir outputs
python external-evaluation.py . outputs/rt2022
Models are trained on shared TON_IoT traffic features, and operating thresholds are selected on the source validation set before evaluation on RT-IoT2022.
6. Repeated CPU profiling
python feature-order-experiment.py --project . --profile
7. Result summaries
python summarize-results.py
To summarize repeated CPU measurements as well, pass the generated CSV path:
python summarize-results.py --cpu-csv path/to/cpu_repeated_processes.csv
Evaluation
The implementation compares CNN-GRU, CNN-LSTM and CNN-only models using four matched training seeds (7, 42, 123 and 2024). The archived evidence includes confusion counts, classification metrics, parameter counts, affine multiply-accumulate operations, checkpoint metrics, and the external dataset evaluation.

Runtime and memory measurements depend on the host hardware and software environment. The included evidence records measurements from a laptop CPU.
Authors
- Muhaimen Hadi Alfatlawi
- Mohd. Hasbullah Omar
- Nik Fatinah N. Mohd Farid
School of Computing, Universiti Utara Malaysia, Malaysia.
