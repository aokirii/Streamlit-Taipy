# streamlit_app.py
import io
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from flaml import AutoML
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

st.set_page_config(page_title="Health Insurance Premium AutoML", layout="wide")

DEFAULT_ESTIMATORS = ["extra_tree", "xgboost", "rf", "lgbm"]

@st.cache_data
def load_csv(uploaded_file, fallback_path):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv(fallback_path)

def preprocess(df: pd.DataFrame):
    df = df.copy()
    if "smoker" in df.columns:
        df["smoker"] = df["smoker"].map({"yes": 1, "no": 0})
    if "sex" in df.columns:
        df["sex"] = df["sex"].map({"male": 1, "female": 0})
    return df

def run_automl(df, estimators, time_budget, test_size, seed, verbose):
    # Çekirdeği koruyoruz: aynı 4 özellik ve hedef
    features = ["age", "sex", "bmi", "smoker"]
    target = "charges"

    missing = [c for c in features + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolon(lar): {missing}")

    X = np.array(df[features])
    y = np.array(df[target])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    automl = AutoML()
    automl.fit(
        X_train, y_train,
        task="regression",
        metric="rmse",
        estimator_list=estimators,
        seed=seed,
        verbose=verbose,
        model_history=True,
        time_budget=time_budget,
    )

    # En iyi modelin test metrikleri
    y_pred_best = automl.predict(X_test)
    mse  = mean_squared_error(y_test, y_pred_best)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_test, y_pred_best)
    r2   = r2_score(y_test, y_pred_best)

    # Karşılaştırma tablosu
    compare = pd.DataFrame({"Actual": y_test, "Predicted": y_pred_best})
    compare["Error"] = compare["Actual"] - compare["Predicted"]
    compare["AbsError"] = compare["Error"].abs()
    compare["APE(%)"] = 100 * compare["AbsError"] / np.clip(compare["Actual"], 1e-9, None)

    # Her estimator için test metrikleri
    rows = []
    for est_name, cfg in automl.best_config_per_estimator.items():
        model = None
        try:
            model = automl.best_model_for_estimator(est_name)
        except Exception:
            model = None
        if model is None:
            continue
        reg = getattr(model, "estimator", model)
        y_pred = reg.predict(X_test)
        mse_i = mean_squared_error(y_test, y_pred)
        rmse_i = np.sqrt(mse_i)
        mae_i  = mean_absolute_error(y_test, y_pred)
        r2_i   = r2_score(y_test, y_pred)
        rows.append({"estimator": est_name, "rmse": rmse_i, "mae": mae_i, "r2": r2_i})
    summary_df = pd.DataFrame(rows).sort_values("rmse") if rows else pd.DataFrame()

    return {
        "automl": automl,
        "best_estimator": automl.best_estimator,
        "best_config": automl.best_config,
        "metrics": {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2},
        "compare": compare,
        "summary_df": summary_df,
        "X_test": X_test, "y_test": y_test
    }

def df_info_text(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.info(buf=buf)
    return buf.getvalue()

def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    pct = (miss / len(df) * 100).round(2) if len(df) else miss
    out = pd.DataFrame({"missing": miss, "missing_%": pct, "dtype": df.dtypes.astype(str)})
    return out.reset_index(names="column").sort_values(["missing", "column"], ascending=[False, True])

def get_columns_by_type(df: pd.DataFrame):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    return num_cols, cat_cols

st.title("🏥 Health Insurance Premium Prediction • AutoML (FLAML)")
st.caption("Streamlit uygulaması • EDA + görselleştirme + AutoML")

with st.sidebar:
    st.header("⚙️ Ayarlar")
    uploaded = st.file_uploader("CSV yükle (opsiyonel)", type=["csv"])
    fallback_path = st.text_input("Dosya yolu (ops.)", "Health_insurancee.csv")

    time_budget = st.number_input("time_budget (sn)", min_value=10, max_value=600, value=120, step=10)
    test_size   = st.slider("test_size", 0.1, 0.5, 0.2, 0.05)
    seed        = st.number_input("seed", min_value=0, max_value=9999, value=42, step=1)
    verbose     = st.selectbox("verbose", options=[0,1,2,3], index=0)
    estimators  = st.multiselect("estimator_list", DEFAULT_ESTIMATORS, default=DEFAULT_ESTIMATORS)

# 1) Veriyi yükle
df_raw = None
load_error = None
try:
    df_raw = load_csv(uploaded, fallback_path)
except Exception as e:
    load_error = str(e)

if load_error:
    st.error(f"Veri yüklenemedi: {load_error}")
elif df_raw is None:
    st.info("Sol menüden dosyayı seç veya yol gir. Varsayılan: `Health_insurancee.csv`")
else:
    # 2) Missing Value ve Info
    st.subheader("1) Veri Ön İncelemesi")
    colA, colB = st.columns([1,1])
    with colA:
        st.write("**İlk 8 satır**")
        st.dataframe(df_raw.head(8), use_container_width=True)
    with colB:
        st.write("**Özet (df.info)**")
        st.text(df_info_text(df_raw))

    st.write("**Missing Value Özeti**")
    st.dataframe(missing_summary(df_raw), use_container_width=True, height=220)

    # 3) Görselleştirme (X/Y ve grafik türü seçimi)
    st.subheader("2) Görselleştirme")
    num_cols, cat_cols = get_columns_by_type(df_raw)

    chart_type = st.selectbox(
        "Grafik türü",
        [
            "Histogram",
            "Scatter",
            "Bar (Kategori Sayımı)",
            "Bar (Kategoriye Göre Agregasyon)",
            "Line (X-Y)",
            "Boxplot",
            "Pie (Kategori Dağılımı)",
        ],
        index=0,
    )

    fig = None
    try:
        if chart_type == "Histogram":
            if not num_cols:
                st.warning("Sayısal kolon yok.")
            else:
                x_col = st.selectbox("X (sayısal)", num_cols)
                bins = st.slider("Bins", 5, 100, 30)
                fig, ax = plt.subplots()
                ax.hist(df_raw[x_col].dropna().values, bins=bins)
                ax.set_xlabel(x_col); ax.set_ylabel("Frekans"); ax.set_title(f"Histogram: {x_col}")

        elif chart_type == "Scatter":
            if len(num_cols) < 2:
                st.warning("En az iki sayısal kolon gerekir.")
            else:
                x_col = st.selectbox("X (sayısal)", num_cols, key="scx")
                y_col = st.selectbox("Y (sayısal)", [c for c in num_cols if c != x_col], key="scy")
                fig, ax = plt.subplots()
                ax.scatter(df_raw[x_col], df_raw[y_col])
                ax.set_xlabel(x_col); ax.set_ylabel(y_col); ax.set_title(f"Scatter: {x_col} vs {y_col}")

        elif chart_type == "Bar (Kategori Sayımı)":
            if not cat_cols:
                st.warning("Kategorik kolon yok.")
            else:
                cat_col = st.selectbox("Kategori", cat_cols)
                top_k = st.slider("Top-K", 3, 30, 10)
                vc = df_raw[cat_col].astype(str).value_counts().head(top_k)
                fig, ax = plt.subplots()
                ax.bar(vc.index.astype(str), vc.values)
                ax.set_xlabel(cat_col); ax.set_ylabel("Adet"); ax.set_title(f"Bar (count): {cat_col}")
                ax.tick_params(axis='x', rotation=30)

        elif chart_type == "Bar (Kategoriye Göre Agregasyon)":
            if not cat_cols or not num_cols:
                st.warning("Kategori ve sayısal kolon gereklidir.")
            else:
                cat_col = st.selectbox("Kategori", cat_cols, key="bcat")
                y_col  = st.selectbox("Y (sayısal)", num_cols, key="bnum")
                agg = st.selectbox("Agregasyon", ["mean", "sum", "median", "min", "max"], index=0)
                g = df_raw.groupby(cat_col, dropna=False)[y_col].agg(agg).sort_values(ascending=False)
                top_k = st.slider("Top-K", 3, 30, 10, key="btop")
                g = g.head(top_k)
                fig, ax = plt.subplots()
                ax.bar(g.index.astype(str), g.values)
                ax.set_xlabel(cat_col); ax.set_ylabel(f"{agg}({y_col})"); ax.set_title(f"{agg} by {cat_col}")
                ax.tick_params(axis='x', rotation=30)

        elif chart_type == "Line (X-Y)":
            # X: sayısal veya tarih; Y: sayısal
            x_options = num_cols + [c for c in df_raw.columns if np.issubdtype(df_raw[c].dtype, np.datetime64)]
            if not x_options or not num_cols:
                st.warning("X için sayısal/tarih, Y için sayısal kolon gerekir.")
            else:
                x_col = st.selectbox("X (sayısal/tarih)", x_options, key="lx")
                y_col = st.selectbox("Y (sayısal)", num_cols, key="ly")
                x_vals = df_raw[x_col]
                fig, ax = plt.subplots()
                ax.plot(x_vals, df_raw[y_col])
                ax.set_xlabel(x_col); ax.set_ylabel(y_col); ax.set_title(f"Line: {x_col} vs {y_col}")

        elif chart_type == "Boxplot":
            if not cat_cols or not num_cols:
                st.warning("Kategori ve sayısal kolon gereklidir.")
            else:
                cat_col = st.selectbox("Kategori", cat_cols, key="bxcat")
                y_col  = st.selectbox("Y (sayısal)", num_cols, key="bxnum")
                data = [df_raw.loc[df_raw[cat_col]==k, y_col].dropna().values for k in df_raw[cat_col].dropna().astype(str).unique()]
                labels = list(df_raw[cat_col].dropna().astype(str).unique())
                fig, ax = plt.subplots()
                ax.boxplot(data, labels=labels, showmeans=True)
                ax.set_xlabel(cat_col); ax.set_ylabel(y_col); ax.set_title(f"Boxplot: {y_col} by {cat_col}")
                ax.tick_params(axis='x', rotation=30)

        elif chart_type == "Pie (Kategori Dağılımı)":
            if not cat_cols:
                st.warning("Kategorik kolon yok.")
            else:
                cat_col = st.selectbox("Kategori", cat_cols, key="piecat")
                top_k = st.slider("Top-K", 3, 15, 8, key="pietop")
                vc = df_raw[cat_col].astype(str).value_counts()
                if len(vc) > top_k:
                    top = vc.head(top_k)
                    other = vc.iloc[top_k:].sum()
                    vc = pd.concat([top, pd.Series({"Other": other})])
                fig, ax = plt.subplots()
                ax.pie(vc.values, labels=vc.index.astype(str), autopct="%1.1f%%")
                ax.set_title(f"Pie: {cat_col}")
        # grafiği bas
        if fig is not None:
            st.pyplot(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Görselleştirme hatası: {e}")

    st.markdown("---")

    # 4) Eğitimi başlat
    st.subheader("3) Model Eğitimi")
    run_btn = st.button("🚀 Eğitimi Başlat")

    if run_btn:
        try:
            with st.spinner("Model eğitiliyor..."):
                df_for_train = preprocess(df_raw)
                out = run_automl(df_for_train, estimators, time_budget, test_size, seed, verbose)
            st.success("Eğitim tamamlandı.")

            col1, col2, col3 = st.columns(3)
            col1.metric("Best Estimator", out["best_estimator"])
            col2.metric("RMSE", f"{out['metrics']['RMSE']:.2f}")
            col3.metric("R²", f"{out['metrics']['R2']:.3f}")

            with st.expander("Best Config (JSON)"):
                st.code(json.dumps(out["best_config"], indent=2), language="json")

            st.subheader("🔎 Karşılaştırma (İlk 10)")
            st.dataframe(out["compare"].head(10), use_container_width=True)

            st.subheader("💥 Hata Bazlı En Kötü 10")
            st.dataframe(out["compare"].sort_values("AbsError", ascending=False).head(10), use_container_width=True)

            if not out["summary_df"].empty:
                st.subheader("📊 Tahminciler Özeti (RMSE artan)")
                st.dataframe(out["summary_df"], use_container_width=True)

            st.download_button(
                "⬇️ Karşılaştırma CSV",
                data=out["compare"].to_csv(index=False).encode("utf-8"),
                file_name="compare.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"Hata: {e}")