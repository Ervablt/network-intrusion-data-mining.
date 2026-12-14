import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_kddcup99
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score
)

warnings.filterwarnings("ignore")

# Klasör yapısını otomatik oluştur
os.makedirs("images", exist_ok=True)
os.makedirs("src", exist_ok=True)

with open("requirements.txt", "w") as f:
    f.write("numpy>=1.24.0\npandas>=2.0.0\nscikit-learn>=1.3.0\nmatplotlib>=3.7.0\nseaborn>=0.12.0\n")

# 1. VERİ SETİNİN YÜKLENMESİ
print("1. Ağ trafiği veri seti yükleniyor...")
kdd = fetch_kddcup99(subset="SA", percent10=True, random_state=42, as_frame=True)
df = kdd.frame.copy()

for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)

df["is_attack"] = df["labels"].apply(lambda x: 0 if x == "normal." else 1)
print(f"Toplam Kayıt: {len(df)} | Özellik Sayısı: {df.shape[1] - 2}")
print("Sınıf Dağılımı (0: Normal, 1: Saldırı):\n", df["is_attack"].value_counts())

# Görsel 1: Sınıf ve Protokol Dağılımı
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.countplot(x="is_attack", data=df, palette=["#F48FB1", "#9575CD"])
plt.title("Ağ Trafiği Sınıf Dağılımı (0: Normal, 1: Saldırı)")
plt.xlabel("Trafik Türü")
plt.ylabel("Paket Sayısı")

plt.subplot(1, 2, 2)
sns.countplot(x="protocol_type", hue="is_attack", data=df, palette=["#81D4FA", "#CE93D8"])
plt.title("Protokol Türüne Göre Saldırı Dağılımı")
plt.xlabel("Protokol")
plt.ylabel("Paket Sayısı")
plt.tight_layout()
plt.savefig("images/class_distribution.png", dpi=300)
plt.show()

# 2. VERİ ÖN İŞLEME
X = df.drop(columns=["labels", "is_attack"])
y = df["is_attack"]

categorical_cols = ["protocol_type", "service", "flag"]
numerical_cols = [col for col in X.columns if col not in categorical_cols]

for col in numerical_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
    ]
)

# 3. PCA İLE BOYUT İNDİRGEME
print("\n2. PCA ile 2B ağ trafiği ayrışması hesaplanıyor...")
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_train_processed[:5000])
y_pca = y_train.iloc[:5000]

plt.figure(figsize=(7, 5))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_pca, cmap="cool", alpha=0.6, s=15)
plt.title(f"PCA 2B Ağ Trafiği İzdüşümü (Açıklanan Varyans: %{sum(pca.explained_variance_ratio_)*100:.1f})")
plt.xlabel("Birinci Temel Bileşen (PC1)")
plt.ylabel("İkinci Temel Bileşen (PC2)")
plt.colorbar(scatter, label="0: Normal | 1: Saldırı")
plt.tight_layout()
plt.savefig("images/pca_visualization.png", dpi=300)
plt.show()

# 4. MODELLERİN EĞİTİMİ VE KARŞILAŞTIRMASI
print("\n3. Veri madenciliği modelleri eğitiliyor...")
models = {
    "Decision Tree (Entropy)": DecisionTreeClassifier(criterion="entropy", max_depth=8, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = []
plt.figure(figsize=(7, 5))

for name, clf in models.items():
    clf.fit(X_train_processed, y_train)
    y_pred = clf.predict(X_test_processed)
    y_prob = clf.predict_proba(X_test_processed)[:, 1]
    
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    results.append({"Model": name, "F1-Score": round(f1, 4), "ROC-AUC": round(auc, 4)})
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})")

iso_forest = IsolationForest(contamination=0.04, random_state=42, n_jobs=-1)
iso_forest.fit(X_train_processed)
iso_test_preds = np.where(iso_forest.predict(X_test_processed) == -1, 1, 0)
iso_f1 = f1_score(y_test, iso_test_preds)
results.append({"Model": "Isolation Forest (Unsupervised)", "F1-Score": round(iso_f1, 4), "ROC-AUC": "-"})

plt.plot([0, 1], [0, 1], "k--", label="Rastgele Tahmin")
plt.title("Saldırı Tespit Modelleri ROC Eğrisi Karşılaştırması")
plt.xlabel("Yanlış Pozitif Oranı (False Positive Rate)")
plt.ylabel("Doğru Pozitif Oranı (True Positive Rate)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("images/roc_comparison.png", dpi=300)
plt.show()

results_df = pd.DataFrame(results)
print("\n--- MODEL PERFORMANS KARŞILAŞTIRMASI ---")
print(results_df.to_string(index=False))

# 5. RANDOM FOREST DETAYLI ANALİZ
best_rf = models["Random Forest"]
y_pred_rf = best_rf.predict(X_test_processed)

print("\n--- RANDOM FOREST SINIFLANDIRMA RAPORU ---")
print(classification_report(y_test, y_pred_rf, target_names=["Normal", "Saldırı"]))

cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=["Normal", "Saldırı"], yticklabels=["Normal", "Saldırı"])
plt.title("Random Forest Karmaşıklık Matrisi")
plt.xlabel("Tahmin Edilen")
plt.ylabel("Gerçek Durum")
plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=300)
plt.show()

feature_names = preprocessor.get_feature_names_out()
importances = pd.Series(best_rf.feature_importances_, index=feature_names).sort_values(ascending=False).head(12)

plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index, palette="RdPu")
plt.title("Saldırı Tespitinde En Kritik 12 Ağ Özelliği")
plt.xlabel("Önem Skoru (Gini Importance)")
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=300)
plt.show()

print("\nİşlem tamamlandı! Sol menüdeki klasör simgesinden 'images/' içindeki grafikleri indirebilirsin.")