import matplotlib.pyplot as plt
import numpy as np

# Models
models = ['Logistic Regression', 'SVM', 'BERT']
x = np.arange(len(models))

# Validation Performance Metrics (in percentage)
accuracy = [95.05, 95.11, 97.07]
precision = [94.5, 94.8, 96.1]
recall = [95.1, 96.1, 97.07]
f1_score = [94.3, 94.1, 96.9]

# Create figure (IEEE single-column size)
plt.figure(figsize=(6,4))

# Plot lines
plt.plot(x, accuracy, marker='o', linewidth=1.5, label='Accuracy')
plt.plot(x, precision, marker='s', linewidth=1.5, linestyle='--', label='Precision')
plt.plot(x, recall, marker='^', linewidth=1.5, linestyle='-.', label='Recall')
plt.plot(x, f1_score, marker='D', linewidth=1.5, linestyle=':', label='F1-Score')

# Axis labels
plt.xlabel('Models')
plt.ylabel('Performance (%)')

# X-axis ticks
plt.xticks(x, models)

# Y-axis limits for better visualization
plt.ylim(90, 100)

# Legend
plt.legend(fontsize=8)

# Grid
plt.grid(True, linestyle='--', linewidth=0.5)

plt.tight_layout()

# Save high-resolution image
plt.savefig('Fig_Validation_Line_Graph.png', dpi=300)

plt.show()