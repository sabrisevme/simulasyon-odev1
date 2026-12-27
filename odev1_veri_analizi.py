"""
Uygulama Ödevi 1: Simülasyon Veri Analizi ve Model Doğrulama
Ders: Simülasyon ve Modelleme
Öğrenci: Sabri Samet Sevme - 2505911001

Gerekli kütüphaneler:
    pip install pandas numpy scipy matplotlib seaborn scikit-learn
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# Dosya ve grafik klasörü ayarları
KLASOR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(KLASOR, "er_wait_time_sim.csv")
FIG_DIR = os.path.join(KLASOR, "grafikler")
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------
# 1. VERİ SETİNİ YÜKLEME VE TEMİZLEME
# ---------------------------------------------------------
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"'{DATA_FILE}' bulunamadı. CSV dosyasını bu .py dosyasıyla aynı klasöre koyun."
    )

df = pd.read_csv(DATA_FILE)
print("Veri seti boyutu:", df.shape)
print("\nEksik değer sayıları (temizleme öncesi):")
print(df.isna().sum())

sayisal_sutunlar = ["reg_wait", "triage_wait", "doc_wait", "reg_service", "doc_service", "los"]

df["class"] = df["class"].fillna(df["class"].mode()[0])
for col in sayisal_sutunlar:
    df[col] = df[col].fillna(df[col].median())

print("\nIQR ile tespit edilen aykırı değer sayıları:")
for col in sayisal_sutunlar:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    aykiri = ((df[col] < max(0, q1 - 1.5 * iqr)) | (df[col] > q3 + 1.5 * iqr)).sum()
    print(f"  {col}: {aykiri} kayıt")

for col in ["doc_wait", "los"]:
    df[col] = df[col].clip(upper=df[col].quantile(0.992))

df["arrival_time"] = pd.to_datetime(df["arrival_time"])
df["arrival_hour"] = df["arrival_time"].dt.hour
df["is_peak"] = (
    ((df["arrival_hour"] >= 9) & (df["arrival_hour"] <= 13))
    | ((df["arrival_hour"] >= 16) & (df["arrival_hour"] <= 20))
).astype(int)

esik = round(df["doc_wait"].quantile(0.75), 2)
df["long_wait"] = (df["doc_wait"] > esik).astype(int)
print(f"\nUzun bekleme eşiği (doc_wait > {esik} dk): {df['long_wait'].sum()} hasta")

print("\nÖzet İstatistikler:")
print(df[sayisal_sutunlar].describe().round(2))


# ---------------------------------------------------------
# 2. DAĞILIM UYUM TESTİ (KS Testi - LOS için)
# ---------------------------------------------------------
print("\n--- Dağılım Uyum Testi (LOS - KS Testi) ---")
los_verisi = df["los"].values
dagilimlar = {
    "Exponential": stats.expon,
    "Lognormal": stats.lognorm,
    "Gamma": stats.gamma,
}
dagilim_sonuc = {}
for ad, dagilim in dagilimlar.items():
    params = dagilim.fit(los_verisi, floc=0)
    ks_stat, p_val = stats.kstest(los_verisi, dagilim.cdf, args=params)
    dagilim_sonuc[ad] = (dagilim, params, ks_stat, p_val)
    print(f"  {ad:12s} -> KS = {ks_stat:.4f}, p-değeri = {p_val:.4f}")


# ---------------------------------------------------------
# 3. REGRESYON MODELLERİ (LOS Tahmini)
# ---------------------------------------------------------
df["cls_yellow"] = (df["class"] == "Yellow").astype(int)
df["cls_red"] = (df["class"] == "Red").astype(int)

reg_ozellikler = ["reg_wait", "triage_wait", "doc_wait", "reg_service", "doc_service", "is_peak", "cls_yellow", "cls_red"]
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    df[reg_ozellikler], df["los"], test_size=0.2, random_state=42
)

print("\n--- Regresyon Sonuçları (LOS Tahmini) ---")
lr_reg = LinearRegression().fit(Xr_train, yr_train)
rf_reg = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42).fit(Xr_train, yr_test if False else yr_train)

en_iyi_tahmin = None
for ad, model in [("Lineer Regresyon", lr_reg), ("Random Forest", rf_reg)]:
    tahmin = model.predict(Xr_test)
    mae = mean_absolute_error(yr_test, tahmin)
    rmse = np.sqrt(mean_squared_error(yr_test, tahmin))
    r2 = r2_score(yr_test, tahmin)
    print(f"  {ad:18s} -> MAE = {mae:.2f} dk | RMSE = {rmse:.2f} dk | R² = {r2:.4f}")
    if ad == "Lineer Regresyon":
        en_iyi_tahmin = tahmin
        lr_r2 = r2


# ---------------------------------------------------------
# 4. SINIFLANDIRMA MODELLERİ (Uzun Bekleme Tahmini)
# ---------------------------------------------------------
clf_ozellikler = ["reg_wait", "triage_wait", "reg_service", "arrival_hour", "is_peak", "cls_yellow", "cls_red"]
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    df[clf_ozellikler], df["long_wait"], test_size=0.2, random_state=42
)

scaler = StandardScaler()
lr_clf = LogisticRegression(random_state=42).fit(scaler.fit_transform(Xc_train), yc_train)
dt_clf = DecisionTreeClassifier(max_depth=4, random_state=42).fit(Xc_train, yc_train)

clf_sonuclar = {
    "Logistic Regression": lr_clf.predict(scaler.transform(Xc_test)),
    "Decision Tree": dt_clf.predict(Xc_test),
}

print("\n--- Sınıflandırma Sonuçları (long_wait Tahmini) ---")
cm_sozluk = {}
for ad, tahmin in clf_sonuclar.items():
    acc = accuracy_score(yc_test, tahmin)
    prec = precision_score(yc_test, tahmin)
    rec = recall_score(yc_test, tahmin)
    f1 = f1_score(yc_test, tahmin)
    print(f"  {ad:20s} -> Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}")
    cm_sozluk[ad] = (confusion_matrix(yc_test, tahmin), acc, f1)


# ---------------------------------------------------------
# 5. TEK PENCEREDE TÜM GRAFİKLER (3x3 Panel)
# ---------------------------------------------------------
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5})

fig, axes = plt.subplots(3, 3, figsize=(14.5, 9.0))
fig.canvas.manager.set_window_title("Sabri Samet Sevme (2505911001) - Ödev 1 Grafik Paneli")
fig.suptitle("Sabri Samet Sevme (2505911001)  |  Uygulama Ödevi 1 Analiz Paneli",
             fontsize=12.5, fontweight="bold", color="#18181b")

siniflar = ["Green", "Yellow", "Red"]

# --- 1. Satır: Veri Dağılımı & Boxplot ---
axes[0, 0].hist(df["doc_wait"], bins=28, color="#18181b", edgecolor="white")
axes[0, 0].set_title("1. doc_wait Histogramı")
axes[0, 0].set_xlabel("Dakika")
axes[0, 0].set_ylabel("Hasta Sayısı")

axes[0, 1].hist(df["los"], bins=28, color="#a63d28", edgecolor="white")
axes[0, 1].set_title("2. LOS Histogramı")
axes[0, 1].set_xlabel("Dakika")

bp = axes[0, 2].boxplot(
    [df[df["class"] == s]["doc_wait"] for s in siniflar],
    tick_labels=["Yeşil", "Sarı", "Kırmızı"],
    patch_artist=True,
)
for patch, renk in zip(bp["boxes"], ["#4d7c0f", "#d97706", "#a63d28"]):
    patch.set_facecolor(renk)
    patch.set_alpha(0.78)
axes[0, 2].set_title("3. Sınıfa Göre doc_wait")
axes[0, 2].set_ylabel("Dakika")

# --- 2. Satır: Korelasyon, Scatter, Dağılım Uyumu ---
korelasyon = df[sayisal_sutunlar + ["is_peak"]].corr()
sns.heatmap(korelasyon, annot=True, fmt=".2f", cmap="Blues", cbar=False,
            annot_kws={"size": 7}, ax=axes[1, 0])
axes[1, 0].set_title("4. Korelasyon Matrisi")
axes[1, 0].tick_params(axis="x", rotation=30, labelsize=7.5)
axes[1, 0].tick_params(axis="y", rotation=0, labelsize=7.5)

renk_map = {"Green": "#4d7c0f", "Yellow": "#d97706", "Red": "#a63d28"}
for s in siniflar:
    alt = df[df["class"] == s]
    axes[1, 1].scatter(alt["doc_wait"], alt["los"], s=8, alpha=0.45, color=renk_map[s], label=s)
axes[1, 1].set_title("5. doc_wait vs LOS")
axes[1, 1].set_xlabel("doc_wait (dk)")
axes[1, 1].set_ylabel("LOS (dk)")
axes[1, 1].legend(fontsize=7.5)

x = np.linspace(los_verisi.min(), np.percentile(los_verisi, 99), 200)
axes[1, 2].hist(los_verisi, bins=28, density=True, color="#d6d1c7", edgecolor="white")
cizgi_stil = {"Exponential": ("#a63d28", "--"), "Lognormal": ("#18181b", "-"), "Gamma": ("#0f766e", "-.")}
for ad, (dagilim, params, ks_stat, _) in dagilim_sonuc.items():
    renk, ls = cizgi_stil[ad]
    axes[1, 2].plot(x, dagilim.pdf(x, *params), color=renk, linestyle=ls, lw=1.7, label=f"{ad} ({ks_stat:.3f})")
axes[1, 2].set_title("6. LOS Dağılım Uyumu (KS)")
axes[1, 2].set_xlabel("LOS (dk)")
axes[1, 2].legend(fontsize=7.5)

# --- 3. Satır: Regresyon & Sınıflandırma ---
axes[2, 0].scatter(yr_test, en_iyi_tahmin, s=11, alpha=0.55, color="#18181b")
mn, mx = yr_test.min(), yr_test.max()
axes[2, 0].plot([mn, mx], [mn, mx], "--", color="#a63d28", lw=1.4, label="İdeal")
axes[2, 0].set_title(f"7. Lineer Regresyon (R²={lr_r2:.3f})")
axes[2, 0].set_xlabel("Gerçek LOS (dk)")
axes[2, 0].set_ylabel("Tahmin (dk)")
axes[2, 0].legend(fontsize=7.5)

for col_idx, ad in [(1, "Logistic Regression"), (2, "Decision Tree")]:
    cm, acc, f1 = cm_sozluk[ad]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[2, col_idx],
                xticklabels=["Normal", "Uzun"], yticklabels=["Normal", "Uzun"],
                annot_kws={"size": 10, "weight": "bold"})
    axes[2, col_idx].set_title(f"{col_idx+7}. {ad}\nAcc={acc:.2f} | F1={f1:.2f}")
    axes[2, col_idx].set_xlabel("Tahmin")
    axes[2, col_idx].set_ylabel("Gerçek")

plt.tight_layout(rect=[0, 0, 1, 0.955])
plt.savefig(os.path.join(FIG_DIR, "tum_grafikler_ozet.png"), dpi=160)
print(f"\nTamamlandı! Özet görsel '{FIG_DIR}/tum_grafikler_ozet.png' olarak kaydedildi.")
plt.show()