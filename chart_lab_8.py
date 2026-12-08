# Chạy:  streamlit run app.py
import re
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

st.set_page_config(page_title="Trực quan hóa mô hình ML - Giá nhà", layout="wide")
st.title("🏠 Trực quan hóa mô hình học máy - Dữ liệu giá nhà")
st.caption("Bài toán: phân loại căn nhà **Giá cao (1)** / **Giá thấp (0)** so với giá trung vị. "
           "Biểu đồ theo Slide 8: Confusion Matrix, Accuracy/Precision/Recall, Decision Boundary.")

# ---------------------------------------------------------------- Sidebar
st.sidebar.header("⚙️ Cấu hình")
uploaded = st.sidebar.file_uploader("Tải house_prices.csv (tuỳ chọn)", type="csv")
csv_path = st.sidebar.text_input("Hoặc đường dẫn file CSV", "house_prices.csv")
test_size = st.sidebar.slider("Tỉ lệ tập kiểm tra", 0.1, 0.4, 0.2, 0.05)
sample_n = st.sidebar.slider("Số mẫu dùng để huấn luyện/đánh giá (giảm để chạy nhanh)",
                             10_000, 170_000, 60_000, 10_000)
n_trees = st.sidebar.slider("Random Forest: số cây", 20, 300, 100, 10)
rf_depth = st.sidebar.slider("Random Forest: max_depth", 4, 25, 16)
dt_depth = st.sidebar.slider("Decision Tree: max_depth", 2, 20, 8)
RS = 42


# ---------------------------------------------------------------- Xử lý dữ liệu
def parse_amount(s):
    m = re.match(r"\s*([\d.]+)\s*(Lac|Cr)", str(s))
    if not m:
        return np.nan
    return float(m.group(1)) * (1e5 if m.group(2) == "Lac" else 1e7)


def parse_num(s):
    m = re.match(r"\s*([\d.]+)", str(s))
    return float(m.group(1)) if m else np.nan


@st.cache_data(show_spinner="Đang đọc & làm sạch dữ liệu...")
def load_clean(source):
    cols = ["Amount(in rupees)", "location", "Carpet Area", "Super Area", "Floor",
            "Transaction", "Furnishing", "Bathroom", "Balcony"]
    df = pd.read_csv(source, usecols=cols)
    df["price"] = df["Amount(in rupees)"].map(parse_amount)
    df["area"] = df["Carpet Area"].map(parse_num).fillna(df["Super Area"].map(parse_num))
    df["bathroom"] = df["Bathroom"].map(parse_num)
    df["balcony"] = df["Balcony"].map(parse_num)
    fl = df["Floor"].astype(str).str.extract(r"(\w+)\s+out of\s+(\d+)")
    df["floor_no"] = pd.to_numeric(fl[0].replace({"Ground": 0}), errors="coerce")
    df["total_floors"] = pd.to_numeric(fl[1], errors="coerce")

    df = df.dropna(subset=["price", "area"])
    df = df[(df["area"].between(100, 10000)) & (df["bathroom"] <= 10)]
    df = df[df["Transaction"].isin(["Resale", "New Property"])]
    top_loc = df["location"].value_counts().head(15).index
    df["location"] = df["location"].where(df["location"].isin(top_loc), "other")
    median_price = df["price"].median()
    df["expensive"] = (df["price"] >= median_price).astype(int)
    return df.reset_index(drop=True), median_price


if uploaded is not None:
    source = uploaded
elif os.path.exists(csv_path):
    source = csv_path
else:
    st.warning("Chưa có dữ liệu. Hãy đặt `house_prices.csv` cùng thư mục với app.py "
               "hoặc tải file lên ở thanh bên.")
    st.stop()

df, median_price = load_clean(source)

num_cols = ["area", "bathroom", "balcony", "floor_no", "total_floors"]
cat_cols = ["location", "Furnishing", "Transaction"]


@st.cache_resource(show_spinner="Đang huấn luyện 3 mô hình...")
def train_all(_df, sample_n, test_size, n_trees, rf_depth, dt_depth):
    d = _df.sample(min(sample_n, len(_df)), random_state=RS)
    X, y = d[num_cols + cat_cols], d["expensive"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=RS, stratify=y)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=dt_depth, random_state=RS),
        "Random Forest": RandomForestClassifier(n_estimators=n_trees, max_depth=rf_depth,
                                                n_jobs=-1, random_state=RS),
    }
    preds, rows = {}, {}
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(X_tr, y_tr)
        p = pipe.predict(X_te)
        preds[name] = p
        rows[name] = {"Accuracy": accuracy_score(y_te, p),
                      "Precision": precision_score(y_te, p),
                      "Recall": recall_score(y_te, p),
                      "F1": f1_score(y_te, p)}
    return pd.DataFrame(rows).T.round(4), preds, y_te.values


res, preds, y_te = train_all(df, sample_n, test_size, n_trees, rf_depth, dt_depth)
best = res["F1"].idxmax()

# ---------------------------------------------------------------- Tổng quan
c1, c2, c3 = st.columns(3)
c1.metric("Số mẫu sau làm sạch", f"{len(df):,}")
c2.metric("Giá trung vị", f"{median_price/1e5:.0f} Lac")
c3.metric("Mô hình tốt nhất (F1)", best)

tab0, tab1, tab2, tab3 = st.tabs(
    ["📋 Dữ liệu", "1️⃣ Confusion Matrix", "2️⃣ Accuracy / Precision / Recall", "3️⃣ Decision Boundary"])

# ---------------------------------------------------------------- Tab 0
with tab0:
    st.dataframe(df[num_cols + cat_cols + ["price", "expensive"]].head(200))
    st.write("Tỉ lệ nhãn:", df["expensive"].value_counts(normalize=True).round(3).to_dict())

# ---------------------------------------------------------------- Tab 1
with tab1:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (name, p) in zip(axes, preds.items()):
        cm = confusion_matrix(y_te, p)
        im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
        ax.set_title(name)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Dự đoán: Thấp", "Dự đoán: Cao"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Thực tế: Thấp", "Thực tế: Cao"])
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > thresh else "black")
        ax.set_xlabel("Predicted label"); ax.set_ylabel("Actual label")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Confusion Matrix - phân loại nhà giá cao / giá thấp", fontsize=14)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    tn, fp, fn, tp = confusion_matrix(y_te, preds[best]).ravel()
    st.markdown(f"**{best}**: TP = {tp:,} · TN = {tn:,} · FP = {fp:,} · FN = {fn:,}")

# ---------------------------------------------------------------- Tab 2
with tab2:
    metrics = ["Accuracy", "Precision", "Recall"]
    x = np.arange(len(metrics)); w = 0.26
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for k, (name, color) in enumerate(zip(res.index, ["tab:blue", "tab:orange", "tab:green"])):
        vals = res.loc[name, metrics].values
        bars = ax.bar(x + (k - 1) * w, vals, w, label=name, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                    ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Values"); ax.set_xlabel("Metrics")
    ax.set_title("Performance Metrics - so sánh 3 mô hình")
    ax.legend(loc="lower right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(res)
    st.info(f"**{best}**: Accuracy {res.loc[best,'Accuracy']:.1%}, "
            f"Precision {res.loc[best,'Precision']:.1%}, Recall {res.loc[best,'Recall']:.1%}.")

# ---------------------------------------------------------------- Tab 3
with tab3:
    n_pts = st.slider("Số điểm vẽ", 100, 1000, 400, 100, key="npts")
    tree_d = st.slider("Decision Tree max_depth (biểu đồ này)", 2, 8, 3, key="bd_depth")

    sub = df.dropna(subset=["bathroom"]).sample(n_pts, random_state=RS)
    X2 = np.column_stack([np.log10(sub["area"]), sub["bathroom"]])
    y2 = sub["expensive"].values
    sc2 = StandardScaler().fit(X2)
    Xs = sc2.transform(X2)

    b_models = {
        "SVM (linear kernel)": SVC(kernel="linear").fit(Xs, y2),
        f"Decision Tree (max_depth={tree_d})":
            DecisionTreeClassifier(max_depth=tree_d, random_state=RS).fit(Xs, y2),
    }
    xx, yy = np.meshgrid(np.linspace(Xs[:, 0].min() - .5, Xs[:, 0].max() + .5, 300),
                         np.linspace(Xs[:, 1].min() - .5, Xs[:, 1].max() + .5, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    inv = sc2.inverse_transform(grid)
    xx_o = (10 ** inv[:, 0]).reshape(xx.shape)
    yy_o = inv[:, 1].reshape(yy.shape)
    jit = np.random.default_rng(RS).normal(0, 0.06, len(y2))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, (name, m) in zip(axes, b_models.items()):
        Z = m.predict(grid).reshape(xx.shape)
        ax.contourf(xx_o, yy_o, Z, alpha=0.4, cmap="coolwarm")
        ax.scatter(sub["area"], sub["bathroom"] + jit, c=y2, cmap="coolwarm",
                   edgecolors="k", s=28)
        ax.set_xscale("log")
        ax.set_xlabel("Diện tích (sqft, thang log)")
        ax.set_title(f"Decision Boundary - {name}")
    axes[0].set_ylabel("Số phòng tắm")
    sm = plt.cm.ScalarMappable(cmap="coolwarm"); sm.set_array([0, 1])
    fig.colorbar(sm, ax=axes, label="Giá cao (1: Yes, 0: No)", fraction=0.025)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Chỉ dùng 2 đặc trưng nên ranh giới không tách hẳn 2 lớp "
               "(thiếu thông tin về thành phố).")