# Ağ Trafiği Anomali ve Saldırı Tespiti (Veri Madenciliği Projesi)

Bu proje, bilgisayar ağlarındaki paket trafiğini analiz ederek normal iletişim ile siber saldırı/anomali girişimlerini ayırt eden uçtan uca bir **Veri Madenciliği** çalışmasıdır.

## Proje Kapsamı ve Metodoloji
Çalışmada **KDD Cup 99** ağ trafiği veri seti üzerinde şu veri madenciliği adımları uygulanmıştır:
1. **Keşifçi Veri Analizi (EDA):** Protokol türleri (`TCP`, `UDP`, `ICMP`) ve sınıf dengesizliği analizi.
2. **Veri Ön İşleme:** Veri sızıntısını (Data Leakage) önleyen `ColumnTransformer` yapısı ile `StandardScaler` ve `OneHotEncoder` dönüşümleri.
3. **Boyut İndirgeme:** `PCA` (Principal Component Analysis) ile yüksek boyutlu ağ özelliklerinin 2 boyutlu uzayda ayrışmasının incelenmesi.
4. **Modelleme (Denetimli & Denetimsiz):**
   - **Decision Tree (Entropy):** Bilgi kazancı tabanlı kural çıkarımı.
   - **Random Forest & Gradient Boosting:** Topluluk (Ensemble) öğrenmesi ile yüksek doğruluklu sınıflandırma.
   - **Isolation Forest:** Etiketsiz verilerde sıfır-gün (zero-day) anomalisi tespiti.

## Görsel Çıktılar

### 1. Sınıf ve Protokol Dağılımı
![Sınıf Dağılımı](images/class_distribution.png)

### 2. PCA 2B Ağ Trafiği İzdüşümü
![PCA Görselleştirmesi](images/pca_visualization.png)

### 3. Model Performans Karşılaştırması (ROC-AUC)
![ROC Karşılaştırması](images/roc_comparison.png)

### 4. Random Forest Karmaşıklık Matrisi ve Kritik Özellikler
| Karmaşıklık Matrisi | En Kritik 12 Ağ Özelliği |
| :---: | :---: |
| ![Confusion Matrix](images/confusion_matrix.png) | ![Feature Importance](images/feature_importance.png) |

## Kurulum ve Çalıştırma
```bash
git clone [https://github.com/Ervablt/network-intrusion-data-mining.git](https://github.com/Ervablt/network-intrusion-data-mining.git)
cd network-intrusion-data-mining
pip install -r requirements.txt
python src/main.py
```