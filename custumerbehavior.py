import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
from sklearn.decomposition import PCA


data = {
    "Age": [25, 34, 45, 29, 41, 23, 36, 52, 47, 31, 39, 28, 55, 33],
    "Gender": [1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0],
    "TimeSpent": [5.2, 3.1, 7.8, 2.5, 6.1, 1.9, 4.7, 8.2, 6.9, 3.4, 5.5, 2.8, 9.1, 3.6],
    "PagesViewed": [12, 8, 20, 6, 15, 4, 10, 25, 18, 9, 14, 7, 30, 10],
    "PreviousPurchases": [2, 0, 5, 1, 3, 0, 2, 7, 4, 1, 3, 1, 8, 2],
    "Income": [3000, 4200, 5200, 2800, 4800, 2500, 3900, 6100, 5400, 3300, 4500, 2900, 7000, 3600],
    "Purchase": [1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)



X = df.drop("Purchase", axis=1)
y = df["Purchase"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)



X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n===== PERFORMANCE MODELE SUPERVISE =====")
print("Accuracy :", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))



cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Matrice de Confusion")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.colorbar()
plt.show()


fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label="AUC = %.2f" % roc_auc)
plt.plot([0, 1], [0, 1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Courbe ROC – Prédiction Achat")
plt.legend()
plt.show()


importance = pd.Series(
    model.coef_[0],
    index=X.columns
).sort_values()

plt.figure()
importance.plot(kind="barh")
plt.title("Importance des variables – Achat Client")
plt.show()


kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

print("SEGMENTATION CLIENT ")
print(df[["Age", "Income", "TimeSpent", "Cluster"]])


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters)
plt.xlabel("Composante Principale 1")
plt.ylabel("Composante Principale 2")
plt.title("Segmentation Client – KMeans (PCA)")
plt.show()



cluster_profile = df.groupby("Cluster").mean()
print("PROFIL DES CLUSTERS")
print(cluster_profile)


nouveau_client = np.array([[32, 1, 4.8, 13, 2, 3800]])
nouveau_client_scaled = scaler.transform(nouveau_client)

prediction = model.predict(nouveau_client_scaled)[0]
probabilite = model.predict_proba(nouveau_client_scaled)[0][1]

print("NOUVEAU CLIENT")
print("Probabilité d'achat :", round(probabilite, 2))
print("Décision :", "ACHAT" if prediction == 1 else "PAS D'ACHAT")
