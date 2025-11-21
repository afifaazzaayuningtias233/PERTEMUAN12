# train_knn.py
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib

# === Load file embeddings.npz ===
data = np.load("embeddings.npz")

X = data["embeddings"]      # fitur embedding
y = data["labels"]          # label nama folder

print("Shape X:", X.shape)
print("Shape y:", y.shape)

# === Train model KNN ===
knn = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
knn.fit(X, y)

# === Simpan model ===
joblib.dump(knn, "knn_model.pkl")
print("Model KNN berhasil disimpan! → knn_model.pkl")
