# Task 1: Quantized Neural Networks – Ergebnisse

Keyword Spotting auf Google Speech Commands v0.2 (11 Klassen, Eingabe 490 Werte, uint8).
Split: 80 % Training / 20 % Validierung (seed 5), Test nur für die Endbewertung.

**PC:** Intel Core i5-10500 @ 3,1 GHz, 12 Threads, 15 GB RAM, nur CPU

---

## 1.2 Standard Training (Float32)

**Architektur:** BatchNorm1d(490) → Linear(490,128) → ReLU → Linear(128,11)
**Training:** Adam, lr 0.001, Batchgröße 128, 20 Epochen, CrossEntropyLoss mit Klassengewichten
**Befehl:** `python model_float32.py float32_base --train --epochs 20 --lr 0.001 --bsize 128`

**Training (Punkt 4)**

| Model size | Time | Accuracy (Validierung) |
|---|---|---|
| 262 KB (268.504 Bytes, `.pt`) | 58,5 s | 73,8 % (bestes Modell, Epoche 16) |

**Test und Kosten (Punkt 5)**

| Accuracy (Test) | Total BOPS | Total Weight Bits |
|---|---|---|
| 73,03 % | 65.667.072 | 2.052.096 |

**Latenz (Punkt 6), 10.083 Testsamples**

| Avg. Time | Min. Time | Max. Time |
|---|---|---|
| 0,0035 s | 0,0034 s | 0,0141 s |

**Verlauf Train/Validation-Accuracy (Punkt 2):** [results/float32_acc.png](results/float32_acc.png)

![Accuracy Float32](results/float32_acc.png)

Beobachtung: Ab etwa Epoche 8 öffnet sich eine Lücke zwischen Train- und Validation-Accuracy
(Overfitting). Die Validierungs-Accuracy erreicht ihr Maximum in Epoche 16, das Modell
mit dem besten Wert wird gespeichert.

**Hinweise zu den Änderungen am Template**
- Ohne Normalisierung der Eingabe lernte das Netz kaum (ca. 6 % Accuracy): Die Werte haben
  einen hohen Grundwert (Mittel 119) bei geringer Streuung (Std 26). `BatchNorm1d(490)` als
  erste Schicht behebt das.
- `test.py`: Eingabe wird durch 255 geteilt, passend zum `ToTensor()` beim Training.
  Vorher lag die Test-Accuracy dort bei 4 %.

---

## 1.3 QAT (Brevitas)

TODO: 3 Quantisierungsstufen trainieren (bestes Modell mindestens 80 % Accuracy).

| # | Konfiguration | Model size | Time | Validation Accuracy |
|---|---|---|---|---|
| 1 | TODO | | | |
| 2 | TODO | | | |
| 3 | TODO | | | |

| # | Accuracy (Test) | Total BOPS | Total Weight Bits |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

Latenz des besten Modells: Avg. TODO, Min. TODO, Max. TODO

---

## 1.4 Vergleich

TODO: Balkendiagramm Float32 gegen 3 Quant-Modelle (Accuracy, BOPS, Latenz).
