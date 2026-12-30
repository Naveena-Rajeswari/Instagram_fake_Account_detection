import matplotlib.pyplot as plt
import numpy as np

# =========================
# COMPARISON FEATURES
# =========================

features = [
    "ML Used",
    "Feature Engg",
    "Bio Analysis",
    "Link Analysis",
    "Hybrid System",
    "Explainability",
    "Edge Case Handling"
]

# Previous Model (0 = No, 1 = Yes)
previous_model = [1, 0, 0, 0, 0, 0, 0]

# Proposed Model (0 = No, 1 = Yes)
proposed_model = [1, 1, 1, 1, 1, 1, 1]

# =========================
# BAR CHART
# =========================

x = np.arange(len(features))
width = 0.35

plt.figure(figsize=(12, 6))

bars1 = plt.bar(x - width/2, previous_model, width, label="Previous Model")
bars2 = plt.bar(x + width/2, proposed_model, width, label="Proposed Model")

plt.xticks(x, features, rotation=25)
plt.yticks([0, 1], ["No", "Yes"])

plt.title("Comparison: Previous Model vs Proposed Model", fontsize=14)
plt.xlabel("Features")
plt.ylabel("Availability")
plt.legend()

# Labels on bars
for bar in bars1:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, h + 0.03,
             "Yes" if h == 1 else "No",
             ha='center', fontsize=9)

for bar in bars2:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, h + 0.03,
             "Yes" if h == 1 else "No",
             ha='center', fontsize=9)

plt.ylim(0, 1.2)
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("comparison_bar_chart.png", dpi=300)
plt.show()

# =========================
# PIE CHART
# =========================

previous_score = sum(previous_model)
proposed_score = sum(proposed_model)

labels = ["Previous Model", "Proposed Model"]
sizes = [previous_score, proposed_score]   

plt.figure(figsize=(6, 6))

plt.pie(
    sizes,
    labels=labels,
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"edgecolor": "black"}
)

plt.title("Overall Capability Comparison")

plt.tight_layout()
plt.savefig("comparison_pie_chart.png", dpi=300)
plt.show()

# =========================
# PRINT SUMMARY
# =========================

print("\nPrevious Model Score:", previous_score, "/ 7")
print("Proposed Model Score:", proposed_score, "/ 7")
print("\nComparison graphs generated successfully!")