import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import LabelEncoder

# =========================
# 1. Load Dataset
# =========================
data = pd.read_csv(r"C:\Users\abina\OneDrive\Desktop\proj code\grpahs\Twitter Sentiments.csv")

print("Columns in dataset:", data.columns)

# =========================
# 2. Select Correct Columns
# =========================
X = data['tweet']     # text column
y = data['label']     # sentiment column

# =========================
# 3. Encode Labels
# =========================
le = LabelEncoder()
y = le.fit_transform(y)

# =========================
# 4. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 5. TF-IDF Vectorization
# =========================
vectorizer = TfidfVectorizer(max_features=3000)
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# =========================
# 6. Train Naive Bayes Model
# =========================
model = MultinomialNB()
model.fit(X_train, y_train)

# =========================
# 7. Predict Probabilities
# =========================
y_prob = model.predict_proba(X_test)[:, 1]

# =========================
# 8. Compute ROC Curve
# =========================
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

print("AUC Score:", roc_auc)

# =========================
# 9. Plot ROC Curve
# =========================
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f'Naive Bayes (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)

# =========================
# 10. Save the Graph
# =========================
save_path = r"C:\Users\abina\OneDrive\Desktop\proj code\grpahs\roc_curve.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')

print("ROC curve saved at:", save_path)

# =========================
# 11. Show Graph
# =========================
plt.show()