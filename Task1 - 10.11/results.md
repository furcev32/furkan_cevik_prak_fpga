# Task 1: Quantized Neural Networks – Results

Keyword spotting on Google Speech Commands v0.2 (11 classes, input 490 values, uint8).
Split: 80 % training / 20 % validation (seed 5), test set only for the final evaluation.

**PC:** Intel Core i5-10500 @ 3.1 GHz, 12 threads, 15 GB RAM, CPU only

**Common training settings (all models):** Adam, lr 0.001 (halved every 5 epochs),
batch size 128, 20 epochs, `CrossEntropyLoss` without class weights. The model with the best
validation accuracy is saved. Epochs are counted from 0 (0-19), as in the plots.

---

## 1.2 Standard Training (Float32)

**Architecture:** BatchNorm1d(490) → Linear(490,128) → ReLU → Linear(128,11)
**Command:** `python model_float32.py float32_nw --train --epochs 20 --lr 0.001 --bsize 128`

**Training (item 4)**

| Model size | Time | Accuracy (validation) |
|---|---|---|
| 262 KB (268,534 bytes, `.pt`) | 1:19 min | 85.6 % (best model, epoch 16) |

**Test and cost (item 5)**

| Accuracy (test) | Total BOPS | Total Weight Bits |
|---|---|---|
| 82.87 % | 65,667,072 | 2,052,096 |

**Latency (item 6), 10,083 test samples**

| Avg. Time | Min. Time | Max. Time |
|---|---|---|
| 0.0045 s | 0.0039 s | 0.0163 s |

**Train/validation accuracy over epochs (item 2):**

![Accuracy Float32](results/float32_nw_acc.png)

---

## 1.3 QAT (Brevitas)

**Architecture (all quantized models):** BatchNorm2d(1) → QuantIdentity → QuantConv2d(1,16,3,padding=1)
→ QuantReLU → MaxPool2d(2) → QuantLinear(1920,128) → QuantReLU → QuantLinear(128,11).
The input (1×490) is reshaped to 1×10×49. Weights and activations use the bit widths
W (weights) and A (activations).

**Command (example W8A8):** `python model_quant.py cnn_w8a8_nw --train --epochs 20 --lr 0.001 --bsize 128 --wbits 8 --abits 8`

| # | Configuration | Model size | Time | Validation Accuracy |
|---|---|---|---|---|
| 1 | W8A8 | 241.5 KiB weights (1,978,496 bits); `.pt`: 1,016,969 bytes | 10:51 min | 85.1 % (epoch 17) |
| 2 | W4A4 | 120.8 KiB weights (989,248 bits); `.pt`: 1,016,969 bytes | 9:47 min | 80.8 % (epoch 14) |
| 3 | W2A4 | 60.4 KiB weights (494,624 bits); `.pt`: 1,016,969 bytes | 9:47 min | 73.8 % (epoch 19) |

The `.pt` file has the same size for all three models because Brevitas stores the weights as
float. The real memory requirement follows from *Total Weight Bits* (÷ 8 ÷ 1024 = KiB). In addition there are biases and BatchNorm parameters in float (< 1 KiB), which qonnx does not count.

| # | Accuracy (test) | Total BOPS | Total Weight Bits |
|---|---|---|---|
| 1 (W8A8) | 82.76 % | 20,334,592 | 1,978,496 |
| 2 (W4A4) | 78.82 % | 5,083,648 | 989,248 |
| 3 (W2A4) | 72.57 % | 2,541,824 | 494,624 |

**Latency of the best model (W8A8), 10,083 test samples**

| Avg. Time | Min. Time | Max. Time |
|---|---|---|
| 0.0129 s | 0.0116 s | 0.2813 s |

The best quantized model (W8A8) reaches 82.76 % test accuracy and thus meets the required 80 %.

**Train/validation accuracy over epochs:**

![W8A8](results/cnn_w8a8_nw_acc.png)
![W4A4](results/cnn_w4a4_nw_acc.png)
![W2A4](results/cnn_w2a4_nw_acc.png)

**Additional run: W2A2.** With 2 bits for weights *and* activations the network hardly learned (validation 65.4 %, test 64.2 %). A model that always predicts "unknown" would reach 63.2 % (val) or 62.6 % (test); W2A2 predicts "unknown" in 93.6 % of the test cases. Therefore
a mixed configuration W2A4 was chosen as the third level. Curve: [results/cnn_w2a2_nw_acc.png](results/cnn_w2a2_nw_acc.png).

**Effect of weights and activations.** From W4A4 to W2A4 only the weights are reduced (-6.3 points test accuracy). In Brevitas, 2-bit weights can only take the values -1, 0, +1. We did not measure the effect of the activations alone (this would require e.g. W8A4).
The input quantization (`QuantIdentity`) also uses A bits. For W2A2 the input is therefore represented with only 2 bits; this probably contributes to the failure of W2A2.

**Notes on the changes to the template**
- Without normalizing the input the network hardly learned (approx. 6 % accuracy): the values have
  a high offset (mean 119) with a small spread (std 26). `BatchNorm` as the
  first layer fixes this (in both scripts).
- `test.py`: the input is divided by 255, matching `ToTensor()` during training.
  Before this change the test accuracy there was 4 %.
- `QuantMaxPool2d` does not exist in Brevitas 0.12.1, so `torch.nn.MaxPool2d` is used instead.
- Input quantization: the template quantizes the input with a fixed 8 bits, now with A bits (same bit width as the activations).
- Class weights removed from the loss: with the weights ('balanced') the validation accuracy was 60-68 % and fluctuated strongly; without them it rose steadily to 85 %. Presumed cause: the weights optimize for rare classes, but accuracy counts all samples equally (63 % of them are "unknown"). We did not measure this effect separately from the learning rate change. Drawback: the balanced accuracy (mean of the per-class recalls) on the test set is only 67.6 % (Float32) and 65.0 % (W8A8).
- Learning rate schedule: the template (`epoch % 40 == 0`) never triggered with 20 epochs, so the
  learning rate is now halved every 5 epochs.

---

## 1.4 Comparison

| Model | Test Accuracy | Total BOPS | Total Weight Bits | Latency (avg.) |
|---|---|---|---|---|
| Float32 (MLP) | 82.87 % | 65,667,072 | 2,052,096 | 0.0045 s |
| CNN W8A8 | 82.76 % | 20,334,592 | 1,978,496 | 0.0129 s |
| CNN W4A4 | 78.82 % | 5,083,648 | 989,248 | 0.0127 s |
| CNN W2A4 | 72.57 % | 2,541,824 | 494,624 | 0.0131 s |

![Comparison](results/comparison.png)

Generated with `python results/plot_comparison.py` (values from the table above).

**Evaluation**
- Fewer bits reduce the cost strongly (BOPS: 20.3 M → 5.1 M → 2.5 M; weight bits are halved
  at each level), but cost accuracy: W8A8 → W4A4 −4.0 points, W4A4 → W2A4 −6.3 points.
- The Float32 MLP and the CNN W8A8 are practically equally accurate (82.87 % / 82.76 %, a difference of 11 out of 10,083 test samples). The CNN needs about 5 times as many MACs (317,728 instead of 64,128). However, at 8x8 bits each MAC costs only 64 instead of 32x32 = 1,024 bit operations. Together this gives about one third of the BOPS. The weight memory of both is almost the same (1.98 vs. 2.05 M bits), because the CNN has about 4 times as many weights. Since architecture and quantization differ at the same time, this comparison does not show the effect of quantization alone.
- Quantization does **not** reduce the latency (all CNNs approx. 0.013 s). `test.py` executes the model with qonnx node by node on the CPU. The quant nodes are simulated in Float32; no real 2/4/8-bit computation takes place. The time depends mainly on the number of nodes (approx. 0.5-0.7 ms overhead per node) and hardly on the amount of computation: the CNN has 16 nodes, the MLP only 6. This is why
  the MLP is faster (0.0045 s). The advantage of quantization (BOPS, memory) would only become visible on an FPGA with dedicated hardware.
