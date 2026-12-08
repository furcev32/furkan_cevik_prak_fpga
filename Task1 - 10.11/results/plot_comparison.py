# Creates results/comparison.png (task 1.4) from the values in results.md.
# Run from the folder "Task1 - 10.11":  python results/plot_comparison.py
import os
import matplotlib.pyplot as plt

models = ["Float32\n(MLP)", "CNN\nW8A8", "CNN\nW4A4", "CNN\nW2A4"]
test_acc = [82.87, 82.76, 78.82, 72.57]                    # %
bops = [65_667_072, 20_334_592, 5_083_648, 2_541_824]      # qonnx-inference-cost
latency = [0.0045, 0.0129, 0.0127, 0.0131]                 # s, test.py --samples -1

colors = ["#888888", "#2b6cb0", "#2b6cb0", "#2b6cb0"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# Test accuracy: axis starts at 0, values in white inside the bars (otherwise the 80 % line hides them)
bars = axes[0].bar(models, test_acc, color=colors)
axes[0].bar_label(bars, labels=["{:.2f}".format(v) for v in test_acc],
                  label_type="center", color="white", fontweight="bold")
axes[0].axhline(80, color="red", linestyle="--", linewidth=1)
axes[0].text(3.4, 81, "80 %", color="red", ha="right", va="bottom", fontsize=9)
axes[0].set_title("Test accuracy")
axes[0].set_ylabel("%")
axes[0].set_ylim(0, max(test_acc) * 1.12)

# BOPS and latency: values above the bars
for ax, title, unit, values, fmt in [
    (axes[1], "Total BOPS", "million", [b / 1e6 for b in bops], "{:.1f}"),
    (axes[2], "Latency (avg.)", "ms", [l * 1000 for l in latency], "{:.1f}"),
]:
    bars = ax.bar(models, values, color=colors)
    ax.bar_label(bars, labels=[fmt.format(v) for v in values])
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.set_ylim(0, max(values) * 1.12)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "comparison.png"), dpi=100)
