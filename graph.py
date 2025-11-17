import json
import matplotlib.pyplot as plt

# load model
model = '790m'  # or '1.4b' or '130m'
with open(f"full_results_{model}.json", "r") as f:
    data = json.load(f)

# Get Values
context_lengths = [item["context_length"] for item in data if item["benchmark"] == "..."] #use any benchmark
f1_scores = [item["f1"] for item in data if item["benchmark"] == "..."] #use any benchmark
print(len(context_lengths), len(f1_scores))

# Plot
plt.figure(figsize=(8, 5))
plt.scatter(context_lengths, f1_scores)
plt.xlabel("Context Length")
plt.ylabel(f"F1 Score")
plt.title(f"Context Length vs F1 Score (Mamba {model})")
plt.grid(True)

plt.show()
