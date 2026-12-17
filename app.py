import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             average_precision_score, roc_auc_score,
                             confusion_matrix, precision_recall_curve)
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

# =============================================================== DATA
CANDIDATES = ["creditcard.csv", "creditcard_sample.csv.gz", "creditcard_sample.csv"]

@st.cache_data(show_spinner="Memuat data...")
def load_data(uploaded):
    if uploaded is not None:
        return pd.read_csv(uploaded), "Upload pengguna"
    for p in CANDIDATES:
        if os.path.exists(p):
            return pd.read_csv(p), p
    return None, None

@st.cache_data(show_spinner="Preprocessing...")
def prepare(df, test_size, drop_dup):
    d = df.drop_duplicates() if drop_dup else df
    X, y = d.drop(columns="Class"), d["Class"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
    sc = RobustScaler().fit(Xtr[["Time", "Amount"]])
    Xtr, Xte = Xtr.copy(), Xte.copy()
    Xtr[["Time", "Amount"]] = sc.transform(Xtr[["Time", "Amount"]])
    Xte[["Time", "Amount"]] = sc.transform(Xte[["Time", "Amount"]])
    return Xtr, Xte, ytr, yte, sc, len(df) - len(d), X.median()

def make_model(name, ytr):
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=2,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    return XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, scale_pos_weight=spw,
                         eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=42)

def cfg():
    return st.session_state.get("test_size", 0.2), st.session_state.get("drop_dup", True)

def need_model():
    if "results" not in st.session_state:
        st.info("Latih model terlebih dahulu di menu **Modelling & Evaluasi**.")
        st.stop()
    return st.session_state["results"], st.session_state["active"]

def verdict(p, thr):
    (st.error if p >= thr else st.success)(
        f"Prediksi: {'FRAUD' if p >= thr else 'NORMAL'} (probabilitas fraud {p:.3f}, threshold {thr:.2f})")

# =============================================================== PAGES
def page_beranda():
    st.title("💳 Credit Card Fraud Detection")
    st.markdown("""
Aplikasi ini mendeteksi **transaksi kartu kredit fraud** (Class = 1) dan **normal** (Class = 0)
menggunakan Machine Learning, mulai dari EDA, preprocessing, reduksi dimensi, modelling,
hingga prediksi satu transaksi maupun massal.

**Kelompok 16** - Egi Nayla Sofyan, Nendang  |  Mata Kuliah Machine Learning / Sains Data
""")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transaksi", f"{len(df):,}")
    c2.metric("Kolom", df.shape[1])
    c3.metric("Fraud", f"{int(df['Class'].sum()):,}")
    c4.metric("Rasio fraud", f"{df['Class'].mean()*100:.2f}%")
    st.info("Gunakan menu di sebelah kiri secara berurutan: Pengantar → Pengolahan & Model → Penerapan.")

    st.divider()
    st.subheader("Anggota Kelompok 16")
    members = [
        ("Egi Nayla Sofyan", "NIM 241011400996"),
        ("Nendang", "NIM 241011403000"),
    ]
    m_cols = st.columns(len(members))
    for col, (nama, nim) in zip(m_cols, members):
        with col:
            st.markdown(f"""
<div style="border: 1px solid rgba(128,128,128,0.25); border-radius: 10px; padding: 16px;">
    <div style="font-weight: 600; font-size: 1.05rem; margin-bottom: 4px;">{nama}</div>
    <div style="color: #6c757d; font-size: 0.9rem;">{nim}</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<br>
<b>Dosen pengampu: Farizi Ilham, M.Kom.</b><br>
<span style="color: #6c757d; font-size: 0.9rem;">Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Pamulang</span>
""", unsafe_allow_html=True)

def page_dataset():
    st.title("🗄️ Tentang Dataset")
    st.markdown("""
| Parameter | Keterangan |
|---|---|
| Nama | Credit Card Fraud Detection |
| Sumber | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| Format | .csv, 284.807 baris × 31 kolom (data asli) |
| Tujuan | Klasifikasi biner: fraud vs normal |
""")
    st.subheader("Data dictionary")
    st.dataframe(pd.DataFrame({
        "Fitur": ["Time", "V1 - V28", "Amount", "Class"],
        "Tipe": ["Float", "Float", "Float", "Integer"],
        "Peran": ["Fitur", "Fitur", "Fitur", "Target"],
        "Keterangan": ["Detik sejak transaksi pertama",
                       "Komponen utama hasil PCA (dianonimkan)",
                       "Nilai transaksi",
                       "0 = normal, 1 = fraud"]}), hide_index=True, use_container_width=True)
    st.subheader("Cuplikan data")
    st.dataframe(df.head(20), use_container_width=True)
    st.caption(f"Sumber data yang sedang dipakai: {src}")

def page_eda():
    st.title("📊 Eksplorasi Data (EDA)")
    t1, t2, t3, t4, t5 = st.tabs(["Ringkasan", "Kualitas Data", "Distribusi Target",
                                  "Amount & Time", "Korelasi"])
    with t1:
        st.write(f"Ukuran data: **{df.shape[0]:,} baris × {df.shape[1]} kolom**")
        st.dataframe(df[["Time", "Amount"]].describe().T, use_container_width=True)
    with t2:
        c1, c2 = st.columns(2)
        c1.metric("Missing values", int(df.isna().sum().sum()))
        c2.metric("Baris duplikat", int(df.duplicated().sum()))
        st.info("Tidak ada missing value → tanpa imputasi. Duplikat dihapus agar tidak terjadi data leakage. "
                "Outlier dipertahankan karena dapat menjadi ciri fraud.")
        fig, ax = plt.subplots(figsize=(8, 3))
        sns.boxplot(x=df["Amount"], ax=ax); ax.set_title("Boxplot Amount")
        st.pyplot(fig)
    with t3:
        vc = df["Class"].value_counts().sort_index()
        st.dataframe(pd.DataFrame({"Kelas": ["0 (Normal)", "1 (Fraud)"], "Jumlah": vc.values,
                                   "Persentase (%)": (vc.values / len(df) * 100).round(3)}),
                     hide_index=True)
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.barplot(x=["Normal", "Fraud"], y=vc.values, ax=ax)
        ax.set_yscale("log"); ax.set_ylabel("Jumlah (skala log)")
        st.pyplot(fig)
        st.warning("Dataset sangat imbalance → akurasi menyesatkan; gunakan Precision, Recall, F1, PR-AUC.")
    with t4:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots()
            sns.histplot(np.log1p(df["Amount"]), bins=50, ax=ax); ax.set_title("Distribusi log(1+Amount)")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots()
            sns.boxplot(data=df, x="Class", y=np.log1p(df["Amount"]), ax=ax)
            ax.set_title("log(1+Amount) per kelas")
            st.pyplot(fig)
        fig, ax = plt.subplots(figsize=(10, 3))
        sns.histplot(data=df, x="Time", hue="Class", bins=60, stat="density", common_norm=False, ax=ax)
        ax.set_title("Distribusi Time per kelas")
        st.pyplot(fig)
    with t5:
        corr = df.corr(numeric_only=True)["Class"].drop("Class").sort_values()
        fig, ax = plt.subplots(figsize=(6, 8))
        corr.plot(kind="barh", ax=ax); ax.set_title("Korelasi Pearson terhadap Class")
        st.pyplot(fig)
        if st.checkbox("Tampilkan heatmap lengkap"):
            fig, ax = plt.subplots(figsize=(12, 9))
            sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0, ax=ax)
            st.pyplot(fig)

def page_preprocessing():
    st.title("🎛️ Preprocessing")
    st.markdown("""
1. Hapus baris duplikat
2. Split data latih/uji secara **stratified** (proporsi fraud terjaga)
3. **RobustScaler** pada `Time` dan `Amount` (fit hanya pada data latih → tanpa leakage)
4. Imbalance ditangani dengan **class weight** saat modelling
""")
    c1, c2 = st.columns(2)
    ts = c1.slider("Ukuran data uji", 0.1, 0.4, cfg()[0], 0.05)
    dd = c2.checkbox("Hapus duplikat", value=cfg()[1])
    st.session_state["test_size"], st.session_state["drop_dup"] = ts, dd
    Xtr, Xte, ytr, yte, sc, removed, _ = prepare(df, ts, dd)
    c = st.columns(4)
    c[0].metric("Duplikat dihapus", f"{removed:,}")
    c[1].metric("Data latih", f"{len(Xtr):,}")
    c[2].metric("Data uji", f"{len(Xte):,}")
    c[3].metric("Fraud di data uji", int(yte.sum()))
    st.subheader("Hasil scaling (5 baris pertama data latih)")
    st.dataframe(Xtr[["Time", "Amount"]].head(), use_container_width=True)

def page_pca():
    st.title("🧬 Reduksi Dimensi (PCA)")
    st.caption("V1-V28 sudah merupakan hasil PCA dari data asli. Di sini PCA diterapkan lagi pada "
               "seluruh 30 fitur (setelah standardisasi) untuk melihat struktur varians dan visualisasi 2D.")
    ts, dd = cfg()
    Xtr, _, ytr, _, _, _, _ = prepare(df, ts, dd)
    Z = StandardScaler().fit_transform(Xtr)
    pca = PCA().fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(np.argmax(cum >= 0.95) + 1)
    c1, c2 = st.columns(2)
    c1.metric("Komponen untuk 95% varians", n95)
    c2.metric("Total fitur", Z.shape[1])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(range(1, len(cum) + 1), cum, marker="o")
    ax.axhline(0.95, color="r", ls="--"); ax.set_xlabel("Jumlah komponen"); ax.set_ylabel("Varians kumulatif")
    ax.set_title("Cumulative explained variance")
    st.pyplot(fig)
    idx = np.concatenate([np.where(ytr.values == 1)[0],
                          np.random.RandomState(42).choice(np.where(ytr.values == 0)[0],
                                                           min(5000, int((ytr == 0).sum())), replace=False)])
    P = PCA(n_components=2).fit_transform(Z[idx])
    fig, ax = plt.subplots(figsize=(7, 5))
    lab = np.where(ytr.values[idx] == 1, "Fraud", "Normal")
    sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=lab, palette={"Normal": "#4c78a8", "Fraud": "#e45756"},
                    s=14, alpha=0.6, ax=ax)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("Proyeksi 2D (sampel normal + semua fraud)")
    st.pyplot(fig)

def page_modelling():
    st.title("🤖 Modelling & Evaluasi")
    models = ["Random Forest", "Logistic Regression"] + (["XGBoost"] if HAS_XGB else [])
    sel = st.multiselect("Pilih model", models, default=models)
    if st.button("🚀 Latih Model", type="primary") and sel:
        ts, dd = cfg()
        Xtr, Xte, ytr, yte, sc, _, med = prepare(df, ts, dd)
        res = {}
        with st.spinner("Training..."):
            for n in sel:
                m = make_model(n, ytr).fit(Xtr, ytr)
                res[n] = m
        st.session_state.update(results=res, active=sel[0], Xte=Xte, yte=yte, scaler=sc,
                                medians=med, cols=list(Xtr.columns))
        st.success("Training selesai.")
    if "results" not in st.session_state:
        st.info("Pilih model lalu klik **Latih Model**.")
        return
    res, Xte, yte = st.session_state["results"], st.session_state["Xte"], st.session_state["yte"]
    rows = []
    for n, m in res.items():
        p = m.predict_proba(Xte)[:, 1]; pr = (p >= 0.5).astype(int)
        rows.append({"Model": n, "Precision": precision_score(yte, pr, zero_division=0),
                     "Recall": recall_score(yte, pr), "F1": f1_score(yte, pr),
                     "PR-AUC": average_precision_score(yte, p), "ROC-AUC": roc_auc_score(yte, p)})
    st.subheader("Perbandingan model (threshold 0,5)")
    comp = pd.DataFrame(rows).set_index("Model")
    st.dataframe(comp.style.format("{:.3f}").highlight_max(axis=0, color="#c6efce"), use_container_width=True)

    names = list(res)
    active = st.selectbox("Model aktif (dipakai di menu Prediksi)", names,
                          index=names.index(st.session_state["active"]) if st.session_state["active"] in names else 0)
    st.session_state["active"] = active
    thr = st.slider("Threshold klasifikasi", 0.01, 0.99, st.session_state.get("thr", 0.5), 0.01)
    st.session_state["thr"] = thr
    m = res[active]; proba = m.predict_proba(Xte)[:, 1]; pred = (proba >= thr).astype(int)
    c = st.columns(5)
    c[0].metric("Precision", f"{precision_score(yte, pred, zero_division=0):.3f}")
    c[1].metric("Recall", f"{recall_score(yte, pred):.3f}")
    c[2].metric("F1-Score", f"{f1_score(yte, pred):.3f}")
    c[3].metric("PR-AUC", f"{average_precision_score(yte, proba):.3f}")
    c[4].metric("ROC-AUC", f"{roc_auc_score(yte, proba):.3f}")
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.heatmap(confusion_matrix(yte, pred), annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion Matrix")
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        for n, mm in res.items():
            p, r, _ = precision_recall_curve(yte, mm.predict_proba(Xte)[:, 1])
            ax.plot(r, p, label=n)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Kurva Precision-Recall"); ax.legend()
        st.pyplot(fig)
    if hasattr(m, "feature_importances_"):
        imp = pd.Series(m.feature_importances_, index=st.session_state["cols"]).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(6, 5))
        imp.plot(kind="barh", ax=ax); ax.set_title(f"15 fitur terpenting - {active}")
        st.pyplot(fig)

def page_single():
    st.title("🔍 Prediksi Satu Transaksi")
    res, active = need_model()
    m, sc = res[active], st.session_state["scaler"]
    cols, med, thr = st.session_state["cols"], st.session_state["medians"], st.session_state.get("thr", 0.5)
    st.caption(f"Model aktif: {active}")
    mode = st.radio("Mode input", ["Ambil sampel dari data uji", "Input manual"], horizontal=True)
    if mode == "Ambil sampel dari data uji":
        Xte, yte = st.session_state["Xte"], st.session_state["yte"]
        kind = st.selectbox("Jenis sampel", ["Acak", "Fraud", "Normal"])
        if st.button("Ambil sampel"):
            idx = yte.index if kind == "Acak" else yte[yte == (1 if kind == "Fraud" else 0)].index
            st.session_state["pick"] = np.random.choice(idx)
        i = st.session_state.get("pick")
        if i is not None and i in Xte.index:
            st.write(f"Label aktual: **{'Fraud' if yte.loc[i] == 1 else 'Normal'}**")
            verdict(float(m.predict_proba(Xte.loc[[i]])[0, 1]), thr)
            st.dataframe(Xte.loc[[i]])
    else:
        st.caption("Fitur yang tidak diisi memakai nilai median data.")
        c = st.columns(4)
        vals = {"Amount": c[0].number_input("Amount", 0.0, 30000.0, 100.0),
                "Time": c[1].number_input("Time (detik)", 0.0, 200000.0, 80000.0)}
        for name, w in [("V14", 1), ("V17", 2), ("V12", 3), ("V10", 0), ("V4", 1), ("V11", 2)]:
            vals[name] = c[w].number_input(name, -30.0, 30.0, float(round(med[name], 2)), key=name)
        if st.button("Prediksi"):
            row = pd.DataFrame([med.to_dict()])[cols]
            for k, v in vals.items():
                row[k] = v
            row[["Time", "Amount"]] = sc.transform(row[["Time", "Amount"]])
            verdict(float(m.predict_proba(row)[0, 1]), thr)

def page_bulk():
    st.title("📤 Prediksi Massal (CSV)")
    res, active = need_model()
    m, sc = res[active], st.session_state["scaler"]
    cols, thr = st.session_state["cols"], st.session_state.get("thr", 0.5)
    st.caption(f"Model aktif: {active} | Threshold: {thr:.2f}")
    st.markdown("File CSV harus berisi kolom: `Time`, `V1`-`V28`, `Amount` (kolom `Class` opsional).")
    tmpl = df.drop(columns="Class").head(20).to_csv(index=False).encode()
    st.download_button("⬇️ Unduh contoh template (20 baris)", tmpl, "template_transaksi.csv", "text/csv")
    up = st.file_uploader("Unggah CSV transaksi", type=["csv"], key="bulk")
    if up is None:
        return
    d = pd.read_csv(up)
    miss = [c for c in cols if c not in d.columns]
    if miss:
        st.error(f"Kolom tidak lengkap: {', '.join(miss)}")
        return
    X = d[cols].copy()
    X[["Time", "Amount"]] = sc.transform(X[["Time", "Amount"]])
    p = m.predict_proba(X)[:, 1]
    out = d.copy()
    out["Prob_Fraud"] = p.round(4)
    out["Prediksi"] = np.where(p >= thr, "Fraud", "Normal")
    c1, c2 = st.columns(2)
    c1.metric("Total transaksi", len(out))
    c2.metric("Diprediksi fraud", int((p >= thr).sum()))
    st.dataframe(out.sort_values("Prob_Fraud", ascending=False), use_container_width=True)
    st.download_button("⬇️ Unduh hasil prediksi", out.to_csv(index=False).encode(),
                       "hasil_prediksi.csv", "text/csv")

def page_kesimpulan():
    st.title("✅ Kesimpulan & Saran")
    st.markdown("""
**Kesimpulan**
- Dataset layak untuk ML: seluruh fitur numerik, tanpa missing value; duplikat dihapus untuk mencegah leakage.
- Ketidakseimbangan kelas ekstrem (fraud ±0,17%) membuat accuracy tidak informatif; evaluasi utama memakai
  **PR-AUC, Recall, Precision, F1**.
- Model berbasis pohon (Random Forest, XGBoost) umumnya unggul dibanding Logistic Regression pada data ini
  (lihat tabel perbandingan di menu Modelling & Evaluasi).
- Threshold dapat disesuaikan: threshold rendah menaikkan Recall (fraud lebih banyak tertangkap) dengan
  konsekuensi lebih banyak false alarm.

**Saran**
- Coba LightGBM/CatBoost dan *hyperparameter tuning* dengan cross-validation.
- Bandingkan dengan SMOTE/undersampling (hanya pada data latih) dan Autoencoder sebagai anomaly detection.
- Gunakan SHAP untuk validasi fitur berpengaruh (V14, V17, V12, V10).
- Pantau model secara berkala karena pola fraud berubah (concept drift).
""")

# =============================================================== NAVIGATION
uploaded = st.sidebar.file_uploader("Unggah creditcard.csv (opsional)", type=["csv"])
df, src = load_data(uploaded)
if df is None:
    st.error("Dataset tidak ditemukan. Unggah creditcard.csv di sidebar atau sertakan creditcard_sample.csv.gz di repo.")
    st.stop()

pg = st.navigation({
    "Pengantar": [
        st.Page(page_beranda, title="Beranda", icon=":material/home:", default=True, url_path="beranda"),
        st.Page(page_dataset, title="Tentang Dataset", icon=":material/database:", url_path="dataset"),
        st.Page(page_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:", url_path="eda"),
    ],
    "Pengolahan & Model": [
        st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:", url_path="preprocessing"),
        st.Page(page_pca, title="Reduksi Dimensi (PCA)", icon=":material/bubble_chart:", url_path="pca"),
        st.Page(page_modelling, title="Modelling & Evaluasi", icon=":material/model_training:", url_path="modelling"),
    ],
    "Penerapan": [
        st.Page(page_single, title="Prediksi Satu Transaksi", icon=":material/person_search:", url_path="prediksi-satu"),
        st.Page(page_bulk, title="Prediksi Massal (CSV)", icon=":material/upload_file:", url_path="prediksi-massal"),
        st.Page(page_kesimpulan, title="Kesimpulan & Saran", icon=":material/task_alt:", url_path="kesimpulan"),
    ],
})
st.sidebar.caption(f"Sumber data: {src}")
pg.run()