import matplotlib.pyplot as plt
import numpy as np

# Models
models = ['Logistic Regression', 'SVM', 'BERT']
x = np.arange(len(models))

# Accuracy Values
training_accuracy = [0.9517, 0.9614, 0.9717]
validation_accuracy = [0.9505, 0.9511, 0.9707]

# Convert accuracy to percentage
training_accuracy = [i * 100 for i in training_accuracy]
validation_accuracy = [i * 100 for i in validation_accuracy]

# Estimated Loss values
training_loss = [1 - i/100 for i in training_accuracy]
validation_loss = [1 - i/100 for i in validation_accuracy]

# IEEE Font
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10

fig, ax1 = plt.subplots(figsize=(6,4))

# Accuracy
ax1.plot(x, training_accuracy, marker='^', linewidth=1.5, label='Training Accuracy')
ax1.plot(x, validation_accuracy, marker='s', linestyle='--', linewidth=1.5, label='Validation Accuracy')

ax1.set_xlabel('Model')
ax1.set_ylabel('Accuracy (%)')
ax1.set_xticks(x)
ax1.set_xticklabels(models)
ax1.set_ylim(94, 98)

# Loss
ax2 = ax1.twinx()

ax2.plot(x, training_loss, marker='o', linestyle=':', linewidth=1.5, label='Training Loss')
ax2.plot(x, validation_loss, marker='D', linestyle='-.', linewidth=1.5, label='Validation Loss')

ax2.set_ylabel('Loss')
ax2.set_ylim(0.02, 0.06)

# Legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=8)

ax1.grid(True, linestyle='--', linewidth=0.5)

plt.tight_layout()
plt.savefig('Fig_Training_Validation_Performance.png', dpi=300)

plt.show()