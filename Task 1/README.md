# Task 1: Quantized Neural Networks (Brevitas) – How to reproduce

The results and their discussion are in [results.md](results.md).
This file explains how to reproduce them.

## Folder structure

```
Task 1/
├── README.md               this file
├── results.md              results of tasks 1.2-1.5
├── results/                accuracy plots, comparison chart and its script
├── Task-1-Brevitas.pdf     task description
└── Task-1-data/            code (all commands below are run from here)
    ├── model_float32.py    float model (task 1.2)
    ├── model_quant.py      quantized Brevitas model (task 1.3)
    ├── test.py             latency measurement with qonnx
    ├── models/             trained final models (.pt and exported .onnx)
    └── data/               dataset (not in the repository, see below)
```

## 1. Environment

Python 3.11. The exact environment is in the repository root:

```bash
conda env create -f environment_nnlab.yml     # creates the env "nnlab"
conda activate nnlab
```

Alternatively, the main packages (brevitas 0.12.1, qonnx 1.0.0, torch 2.8.0, ...) are listed in
`requirements.txt`: `pip install -r requirements.txt`.

## 2. Data

The dataset files from the course are not in the repository. Copy them to `Task-1-data/data/`:

```
Task-1-data/data/kws_train_X.npy
Task-1-data/data/kws_train_Y.npy
Task-1-data/data/kws_test_X.npy
Task-1-data/data/kws_test_Y.npy
```

## 3. Reproduce the results with the provided models (no training needed)

All commands are run inside `Task-1-data/`. The trained models are already in `models/`.

**Test accuracy**

```bash
python model_float32.py float32_nw
python model_quant.py cnn_w8a8_nw --wbits 8 --abits 8
python model_quant.py cnn_w4a4_nw --wbits 4 --abits 4
python model_quant.py cnn_w2a4_nw --wbits 2 --abits 4
python model_quant.py cnn_w2a2_nw --wbits 2 --abits 2
```

`--wbits` and `--abits` must match the model, otherwise it is evaluated with the wrong bit widths.

**Inference cost (Total BOPS, Total Weight Bits)**

```bash
qonnx-inference-cost models/float32_nw.onnx --preprocess=True --discount-sparsity=False
qonnx-inference-cost models/cnn_w8a8_nw.onnx --preprocess=True --discount-sparsity=False
qonnx-inference-cost models/cnn_w4a4_nw.onnx --preprocess=True --discount-sparsity=False
qonnx-inference-cost models/cnn_w2a4_nw.onnx --preprocess=True --discount-sparsity=False
qonnx-inference-cost models/cnn_w2a2_nw.onnx --preprocess=True --discount-sparsity=False
```

**Latency (all 10,083 test samples, approx. 1-3 min per model)**

```bash
python test.py --model models/float32_nw.onnx --samples -1
python test.py --model models/cnn_w8a8_nw.onnx --samples -1
```

`test.py` also writes a file `models/<name>_post.onnx`; it is only a by-product.

**Expected values**

| Model | Test accuracy | Total BOPS | Total Weight Bits | Latency (avg.) |
|---|---|---|---|---|
| float32_nw | 82.87 % | 65,667,072 | 2,052,096 | 0.0045 s |
| cnn_w8a8_nw | 82.76 % | 20,334,592 | 1,978,496 | 0.0129 s |
| cnn_w4a4_nw | 78.82 % | 5,083,648 | 989,248 | 0.0127 s |
| cnn_w2a4_nw | 72.57 % | 2,541,824 | 494,624 | 0.0131 s |
| cnn_w2a2_nw | 64.21 % | 1,270,912 | 494,624 | – |

Accuracy and inference cost should match exactly. The latency depends on the CPU
(ours: Intel Core i5-10500).

**Comparison chart** (run from `Task 1/`): `python results/plot_comparison.py`

## 4. Retrain the models (optional)

Training overwrites the files in `models/`. Run inside `Task-1-data/`:

```bash
python model_float32.py float32_nw  --train --epochs 20 --lr 0.001 --bsize 128
python model_quant.py   cnn_w8a8_nw --train --epochs 20 --lr 0.001 --bsize 128 --wbits 8 --abits 8
python model_quant.py   cnn_w4a4_nw --train --epochs 20 --lr 0.001 --bsize 128 --wbits 4 --abits 4
python model_quant.py   cnn_w2a4_nw --train --epochs 20 --lr 0.001 --bsize 128 --wbits 2 --abits 4
python model_quant.py   cnn_w2a2_nw --train --epochs 20 --lr 0.001 --bsize 128 --wbits 2 --abits 2
```

Each run saves the model with the best validation accuracy (`.pt`), exports it to `.onnx` and
saves the accuracy plot `models/<name>_acc.png`. The seed is fixed (5), but results on other
hardware or library versions may differ slightly. Training times on our CPU: approx. 1:20 min
(float) and 10-11 min per quantized model.
