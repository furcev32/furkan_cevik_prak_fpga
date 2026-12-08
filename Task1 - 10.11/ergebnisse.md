# Task 1: Quantized Neural Networks – Ergebnisse

Keyword Spotting auf Google Speech Commands v0.2 (11 Klassen, Eingabe 490 Werte, uint8).
Split: 80 % Training / 20 % Validierung (seed 5), Test nur für die Endbewertung.

**PC:** Intel Core i5-10500 @ 3,1 GHz, 12 Threads, 15 GB RAM, nur CPU

**Gemeinsame Trainingseinstellungen (alle Modelle):** Adam, lr 0.001 (alle 5 Epochen halbiert),
Batchgröße 128, 20 Epochen, `CrossEntropyLoss` ohne Klassengewichte. Gespeichert wird das Modell
mit der besten Validierungs-Accuracy. Epochen werden ab 0 gezählt (0-19), wie in den Plots.

---

## 1.2 Standard Training (Float32)

**Architektur:** BatchNorm1d(490) → Linear(490,128) → ReLU → Linear(128,11)
**Befehl:** `python model_float32.py float32_nw --train --epochs 20 --lr 0.001 --bsize 128`

**Training (Punkt 4)**

| Model size | Time | Accuracy (Validierung) |
|---|---|---|
| 262 KB (268.534 Bytes, `.pt`) | 1:19 min | 85,6 % (bestes Modell, Epoche 16) |

**Test und Kosten (Punkt 5)**

| Accuracy (Test) | Total BOPS | Total Weight Bits |
|---|---|---|
| 82,87 % | 65.667.072 | 2.052.096 |

**Latenz (Punkt 6), 10.083 Testsamples**

| Avg. Time | Min. Time | Max. Time |
|---|---|---|
| 0,0045 s | 0,0039 s | 0,0163 s |

**Verlauf Train/Validation-Accuracy (Punkt 2):**

![Accuracy Float32](results/float32_nw_acc.png)

---

## 1.3 QAT (Brevitas)

**Architektur (alle Quant-Modelle):** BatchNorm2d(1) → QuantIdentity → QuantConv2d(1,16,3,padding=1)
→ QuantReLU → MaxPool2d(2) → QuantLinear(1920,128) → QuantReLU → QuantLinear(128,11).
Die Eingabe (1×490) wird zu 1×10×49 umgeformt. Gewichte und Aktivierungen haben die Bitbreiten
W (Gewichte) und A (Aktivierungen).

**Befehl (Beispiel W8A8):** `python model_quant.py cnn_w8a8_nw --train --epochs 20 --lr 0.001 --bsize 128 --wbits 8 --abits 8`

| # | Konfiguration | Model size | Time | Validation Accuracy |
|---|---|---|---|---|
| 1 | W8A8 | 241,5 KiB Gewichte (1.978.496 Bit); `.pt`: 1.016.969 Bytes | 10:51 min | 85,1 % (Epoche 17) |
| 2 | W4A4 | 120,8 KiB Gewichte (989.248 Bit); `.pt`: 1.016.969 Bytes | 9:47 min | 80,8 % (Epoche 14) |
| 3 | W2A4 | 60,4 KiB Gewichte (494.624 Bit); `.pt`: 1.016.969 Bytes | 9:47 min | 73,8 % (Epoche 19) |

Die `.pt`-Datei ist bei allen drei Modellen gleich groß, weil Brevitas die Gewichte als Float
speichert. Der echte Speicherbedarf ergibt sich aus *Total Weight Bits* (÷ 8 ÷ 1024 = KiB). Dazu kommen Biases und BatchNorm in Float (< 1 KiB), die qonnx nicht mitzählt.

| # | Accuracy (Test) | Total BOPS | Total Weight Bits |
|---|---|---|---|
| 1 (W8A8) | 82,76 % | 20.334.592 | 1.978.496 |
| 2 (W4A4) | 78,82 % | 5.083.648 | 989.248 |
| 3 (W2A4) | 72,57 % | 2.541.824 | 494.624 |

**Latenz des besten Modells (W8A8), 10.083 Testsamples**

| Avg. Time | Min. Time | Max. Time |
|---|---|---|
| 0,0129 s | 0,0116 s | 0,2813 s |

Das beste Quant-Modell (W8A8) erreicht 82,76 % Test-Accuracy und erfüllt damit die geforderten 80 %.

**Verläufe Train/Validation-Accuracy:**

![W8A8](results/cnn_w8a8_nw_acc.png)
![W4A4](results/cnn_w4a4_nw_acc.png)
![W2A4](results/cnn_w2a4_nw_acc.png)

**Zusatz: W2A2.** Mit 2 Bit für Gewichte *und* Aktivierungen lernte das Netz kaum (Validierung 65,4 %, Test 64,2 %). Ein Modell, das immer „unknown“ sagt, käme auf 63,2 % (Val) bzw. 62,6 % (Test); W2A2 sagt in 93,6 % der Testfälle „unknown“. Deshalb wurde
als dritte Stufe eine gemischte Konfiguration W2A4 gewählt. Verlauf: [results/cnn_w2a2_nw_acc.png](results/cnn_w2a2_nw_acc.png).

**Einfluss von Gewichten und Aktivierungen.** Von W4A4 zu W2A4 werden nur die Gewichte verringert (-6,3 Punkte Test-Accuracy). 2-Bit-Gewichte haben bei Brevitas nur die Werte -1, 0, +1. Den Einfluss der Aktivierungen allein haben wir nicht gemessen (dafür wäre z.B. W8A4 nötig).
Die Eingangs-Quantisierung (`QuantIdentity`) nutzt ebenfalls A Bit. Bei W2A2 wird die Eingabe also mit nur 2 Bit dargestellt; das erklärt das Scheitern von W2A2 vermutlich mit.

**Hinweise zu den Änderungen am Template**
- Ohne Normalisierung der Eingabe lernte das Netz kaum (ca. 6 % Accuracy): Die Werte haben
  einen hohen Grundwert (Mittel 119) bei geringer Streuung (Std 26). `BatchNorm` als
  erste Schicht behebt das (in beiden Skripten).
- `test.py`: Eingabe wird durch 255 geteilt, passend zum `ToTensor()` beim Training.
  Vorher lag die Test-Accuracy dort bei 4 %.
- `QuantMaxPool2d` gibt es in Brevitas 0.12.1 nicht, stattdessen wird `torch.nn.MaxPool2d` benutzt.
- Eingangs-Quantisierung: Die Vorlage quantisiert die Eingabe fest mit 8 Bit, jetzt mit A Bit (gleiche Bitbreite wie die Aktivierungen).
- Klassengewichte im Loss entfernt: Mit den Gewichten ('balanced') lag die Validierungs-Accuracy bei 60-68 % und schwankte stark, ohne sie stieg sie stabil auf 85 %. Vermutete Ursache: Die Gewichte optimieren auf seltene Klassen, die Accuracy zählt aber alle Samples gleich (63 % davon „unknown“). Den Effekt haben wir nicht getrennt von der Lernraten-Änderung gemessen. Nachteil: Die Balanced Accuracy (Mittel der Recalls je Klasse) liegt auf dem Test-Set nur bei 67,6 % (Float32) bzw. 65,0 % (W8A8).
- Lernraten-Schedule: Die Vorlage (`epoch % 40 == 0`) griff bei 20 Epochen nie, deshalb wird die
  Lernrate jetzt alle 5 Epochen halbiert.

---

## 1.4 Vergleich

| Modell | Test-Accuracy | Total BOPS | Total Weight Bits | Latenz (Avg.) |
|---|---|---|---|---|
| Float32 (MLP) | 82,87 % | 65.667.072 | 2.052.096 | 0,0045 s |
| CNN W8A8 | 82,76 % | 20.334.592 | 1.978.496 | 0,0129 s |
| CNN W4A4 | 78,82 % | 5.083.648 | 989.248 | 0,0127 s |
| CNN W2A4 | 72,57 % | 2.541.824 | 494.624 | 0,0131 s |

![Vergleich](results/vergleich.png)

Erzeugt mit `python results/plot_vergleich.py` (Werte aus der Tabelle oben).

**Auswertung**
- Weniger Bits senken die Kosten stark (BOPS: 20,3 Mio. → 5,1 Mio. → 2,5 Mio.; Weight Bits halbieren
  sich je Stufe), kosten aber Accuracy: W8A8 → W4A4 −4,0 Punkte, W4A4 → W2A4 −6,3 Punkte.
- Das Float32-MLP und das CNN W8A8 sind praktisch gleich genau (82,87 % / 82,76 %, Unterschied 11 von 10.083 Testsamples). Das CNN braucht etwa 5-mal so viele MACs (317.728 statt 64.128). Jede MAC kostet bei 8x8 Bit aber nur 64 statt 32x32 = 1.024 Bitoperationen. Zusammen ergibt das etwa ein Drittel der BOPS. Beim Gewichtsspeicher sind beide fast gleich (1,98 vs. 2,05 Mio. Bit), weil das CNN rund 4-mal so viele Gewichte hat. Da sich Architektur und Quantisierung gleichzeitig unterscheiden, zeigt dieser Vergleich nicht den Einfluss der Quantisierung allein.
- Die Latenz sinkt durch Quantisierung **nicht** (alle CNNs ca. 0,013 s). `test.py` führt das Modell mit qonnx Knoten für Knoten auf der CPU aus. Die Quant-Knoten werden dabei in Float32 simuliert, eine echte 2/4/8-Bit-Rechnung findet nicht statt. Die Zeit hängt vor allem von der Anzahl der Knoten ab (je Knoten ca. 0,5-0,7 ms Verwaltungsaufwand), kaum von der Rechenmenge: Das CNN hat 16 Knoten, das MLP nur 6. Deshalb ist 
das MLP schneller (0,0045 s). Der Vorteil der Quantisierung (BOPS, Speicher) würde erst auf einem FPGA mit angepasster Hardware sichtbar.
 