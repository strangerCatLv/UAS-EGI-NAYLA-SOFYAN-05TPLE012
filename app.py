import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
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

# ---------------------------------------------------------------- data
CANDIDATES = ["creditcard.csv", "creditcard_sample.csv.gz", "creditcard_sample.csv"]

@st.cache_data(show_spinner="Memuat data...")
def load_data(uploaded):
    if uploaded is not None:
        return pd.read_csv(uploaded), "Upload pengguna"
    for p in CANDIDATES:
        if os.path.exists(p):
            return pd.read_csv(p), p
    return None, None

st.sidebar.title("💳 Fraud Detection")
uploaded = st.sidebar.file_uploader("Unggah creditcard.csv (opsional)", type=["csv"])
df, src = load_data(uploaded)
if df is None:
    st.error("Dataset tidak ditemukan. Unggah creditcard.csv di sidebar atau sertakan creditcard_sample.csv.gz di repo.")
    st.stop()
st.sidebar.caption(f"Sumber data: {src}")

page = st.sidebar.radio("Menu", ["1. Beranda", "2. EDA", "3. Preprocessing & Modeling",
                                 "4. Evaluasi Metrik", "5. Prediksi"])

# ---------------------------------------------------------------- 1
if page == "1. Beranda":
    st.title("💳 Credit Card Fraud Detection")
    st.markdown("""
Aplikasi ini mendeteksi **transaksi kartu kredit fraud** (Class = 1) vs **normal** (Class = 0)
menggunakan Machine Learning, mulai dari EDA, preprocessing, modeling, evaluasi, hingga prediksi.

**Kelompok 16** - Egi Nayla Sofyan, Nendang

**Karakteristik dataset**
- 284.807 transaksi (data asli) × 31 kolom, seluruhnya numerik
- `Time`, `Amount`, `V1–V28` (hasil PCA), `Class` (target)
- Sangat tidak seimbang: fraud hanya 0,17% → evaluasi memakai Precision, Recall, F1, PR-AUC
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris (data yang dimuat)", f"{len(df):,}")
    c2.metric("Kolom", df.shape[1])
    c3.metric("Fraud", f"{int(df['Class'].sum()):,}")
    st.dataframe(df.head(10), use_container_width=True)

# ---------------------------------------------------------------- 2
elif page == "2. EDA":
    st.title("📊 Exploratory Data Analysis")
    t1, t2, t3, t4, t5 = st.tabs(["Ringkasan", "Kualitas Data", "Distribusi Target",
                                  "Amount & Time", "Korelasi"])
    with t1:
        st.write(f"Ukuran data: **{df.shape[0]:,} baris × {df.shape[1]} kolom**")
        st.dataframe(pd.DataFrame({"Tipe": df.dtypes.astype(str)}).T, use_container_width=True)
        st.subheader("Statistik deskriptif")
        st.dataframe(df[["Time", "Amount"]].describe().T, use_container_width=True)
    with t2:
        miss = int(df.isna().sum().sum())
        dup = int(df.duplicated().sum())
        c1, c2 = st.columns(2)
        c1.metric("Missing values", miss)
        c2.metric("Baris duplikat", dup)
        st.info("Missing value tidak ada → tidak perlu imputasi. Duplikat dihapus saat preprocessing "
                "untuk mencegah data leakage. Outlier dipertahankan karena bisa menjadi ciri fraud.")
        fig, ax = plt.subplots(figsize=(8, 3))
        sns.boxplot(x=df["Amount"], ax=ax); ax.set_title("Boxplot Amount (outlier)")
        st.pyplot(fig)
    with t3:
        vc = df["Class"].value_counts().sort_index()
        tbl = pd.DataFrame({"Kelas": ["0 (Normal)", "1 (Fraud)"], "Jumlah": vc.values,
                            "Persentase (%)": (vc.values / len(df) * 100).round(3)})
        st.dataframe(tbl, hide_index=True)
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.barplot(x=["Normal", "Fraud"], y=vc.values, ax=ax)
        ax.set_yscale("log"); ax.set_ylabel("Jumlah (skala log)")
        st.pyplot(fig)
        st.warning("Dataset sangat imbalance. Model yang menebak semua 'normal' akan akurasi tinggi "
                   "tetapi gagal mendeteksi fraud (accuracy paradox).")
    with t4:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots()
            sns.histplot(np.log1p(df["Amount"]), bins=50, ax=ax)
            ax.set_title("Distribusi log(1+Amount)")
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
        corr.plot(kind="barh", ax=ax); ax.set_title("Korelasi Pearson fitur terhadap Class")
        st.pyplot(fig)
        st.write("Fitur korelasi tertinggi (absolut):")
        st.dataframe(corr.reindex(corr.abs().sort_values(ascending=False).index).head(10).to_frame("Korelasi"))
        if st.checkbox("Tampilkan heatmap lengkap"):
            fig, ax = plt.subplots(figsize=(12, 9))
            sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0, ax=ax)
            st.pyplot(fig)

# ---------------------------------------------------------------- 3
elif page == "3. Preprocessing & Modeling":
    st.title("⚙️ Preprocessing & Modeling")
    st.markdown("""
**Tahapan:** hapus duplikat → split stratified → `RobustScaler` pada Time & Amount (fit hanya di data latih)
→ tangani imbalance dengan *class weight* → latih model.
""")
    c1, c2, c3 = st.columns(3)
    models = ["Random Forest", "Logistic Regression"] + (["XGBoost"] if HAS_XGB else [])
    model_name = c1.selectbox("Model", models)
    test_size = c2.slider("Ukuran data uji", 0.1, 0.4, 0.2, 0.05)
    drop_dup = c3.checkbox("Hapus duplikat", value=True)

    if st.button("🚀 Latih Model", type="primary"):
        with st.spinner("Training..."):
            d = df.drop_duplicates() if drop_dup else df
            X, y = d.drop(columns="Class"), d["Class"]
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size,
                                                  stratify=y, random_state=42)
            sc = RobustScaler().fit(Xtr[["Time", "Amount"]])
            Xtr, Xte = Xtr.copy(), Xte.copy()
            Xtr[["Time", "Amount"]] = sc.transform(Xtr[["Time", "Amount"]])
            Xte[["Time", "Amount"]] = sc.transform(Xte[["Time", "Amount"]])
            spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
            if model_name == "Random Forest":
                m = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=2,
                                           class_weight="balanced_subsample", n_jobs=-1, random_state=42)
            elif model_name == "Logistic Regression":
                m = LogisticRegression(max_iter=1000, class_weight="balanced")
            else:
                m = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                  scale_pos_weight=spw, eval_metric="aucpr",
                                  tree_method="hist", n_jobs=-1, random_state=42)
            m.fit(Xtr, ytr)
            st.session_state.update(model=m, scaler=sc, Xte=Xte, yte=yte, model_name=model_name,
                                    cols=list(X.columns), medians=X.median(), n_train=len(Xtr))
        st.success(f"Model {model_name} selesai dilatih "
                   f"({st.session_state['n_train']:,} data latih, {len(yte):,} data uji). "
                   "Lihat hasil di menu 'Evaluasi Metrik'.")
    st.caption("Catatan: Autoencoder pada laporan karakteristik dataset diusulkan sebagai pembanding; "
               "di aplikasi ini dipakai model yang ringan agar berjalan di Streamlit Community Cloud.")

# ---------------------------------------------------------------- 4
elif page == "4. Evaluasi Metrik":
    st.title("📈 Evaluasi Metrik")
    if "model" not in st.session_state:
        st.info("Latih model terlebih dahulu di menu 'Preprocessing & Modeling'.")
        st.stop()
    m, Xte, yte = st.session_state["model"], st.session_state["Xte"], st.session_state["yte"]
    proba = m.predict_proba(Xte)[:, 1]
    thr = st.slider("Threshold klasifikasi", 0.01, 0.99, 0.5, 0.01)
    pred = (proba >= thr).astype(int)
    st.subheader(f"Model: {st.session_state['model_name']}")
    c = st.columns(5)
    c[0].metric("Precision", f"{precision_score(yte, pred, zero_division=0):.3f}")
    c[1].metric("Recall", f"{recall_score(yte, pred):.3f}")
    c[2].metric("F1-Score", f"{f1_score(yte, pred):.3f}")
    c[3].metric("PR-AUC", f"{average_precision_score(yte, proba):.3f}")
    c[4].metric("ROC-AUC", f"{roc_auc_score(yte, proba):.3f}")

    c1, c2 = st.columns(2)
    with c1:
        cm = confusion_matrix(yte, pred)
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion Matrix")
        st.pyplot(fig)
    with c2:
        p, r, _ = precision_recall_curve(yte, proba)
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.plot(r, p); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title("Kurva Precision-Recall")
        st.pyplot(fig)

    if hasattr(m, "feature_importances_"):
        imp = pd.Series(m.feature_importances_, index=st.session_state["cols"]).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(6, 5))
        imp.plot(kind="barh", ax=ax); ax.set_title("15 Fitur terpenting")
        st.pyplot(fig)
    st.caption("Karena data sangat imbalance, gunakan Recall/Precision/F1/PR-AUC, bukan accuracy.")

# ---------------------------------------------------------------- 5
else:
    st.title("🔮 Prediksi Transaksi")
    if "model" not in st.session_state:
        st.info("Latih model terlebih dahulu di menu 'Preprocessing & Modeling'.")
        st.stop()
    m, sc, cols = st.session_state["model"], st.session_state["scaler"], st.session_state["cols"]
    med = st.session_state["medians"]
    mode = st.radio("Mode input", ["Ambil sampel dari data uji", "Input manual"], horizontal=True)

    if mode == "Ambil sampel dari data uji":
        Xte, yte = st.session_state["Xte"], st.session_state["yte"]
        kind = st.selectbox("Jenis sampel", ["Acak", "Fraud", "Normal"])
        if st.button("Ambil sampel"):
            idx = yte.index if kind == "Acak" else yte[yte == (1 if kind == "Fraud" else 0)].index
            st.session_state["pick"] = np.random.choice(idx)
        if "pick" in st.session_state and st.session_state["pick"] in Xte.index:
            i = st.session_state["pick"]
            row = Xte.loc[[i]]
            pr = float(m.predict_proba(row)[0, 1])
            st.write(f"Label aktual: **{'Fraud' if yte.loc[i] == 1 else 'Normal'}**")
            (st.error if pr >= 0.5 else st.success)(
                f"Prediksi: {'FRAUD' if pr >= 0.5 else 'NORMAL'} (probabilitas fraud {pr:.3f})")
            st.dataframe(row)
    else:
        st.caption("Fitur lain diisi nilai median data.")
        c = st.columns(4)
        vals = {"Amount": c[0].number_input("Amount", 0.0, 30000.0, 100.0),
                "Time": c[1].number_input("Time (detik)", 0.0, 200000.0, 80000.0)}
        for k, (name, w) in enumerate([("V14", 1), ("V17", 2), ("V12", 3), ("V10", 0),
                                       ("V4", 1), ("V11", 2)]):
            vals[name] = c[w].number_input(name, -30.0, 30.0, float(round(med[name], 2)), key=name)
        if st.button("Prediksi"):
            row = pd.DataFrame([med.to_dict()])[cols]
            for k, v in vals.items():
                row[k] = v
            row[["Time", "Amount"]] = sc.transform(row[["Time", "Amount"]])
            pr = float(m.predict_proba(row)[0, 1])
            (st.error if pr >= 0.5 else st.success)(
                f"Prediksi: {'FRAUD' if pr >= 0.5 else 'NORMAL'} (probabilitas fraud {pr:.3f})")