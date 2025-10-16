# taipy_app.py
import io
import json
import numpy as np
import pandas as pd
from flaml import AutoML
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from taipy.gui import Gui, notify

# ---------- Ayarlar ----------
DEFAULT_ESTIMATORS = ["extra_tree", "xgboost", "rf", "lgbm"]

# ---------- State Değişkenleri ----------
csv_path: str = "Health_insurancee.csv"
time_budget: int = 120
test_size: float = 0.2
seed: int = 42
verbose: int = 0
all_estimators = DEFAULT_ESTIMATORS
estimators = DEFAULT_ESTIMATORS.copy()

# Eğitim state
trained: bool = False
best_estimator: str = "-"
best_config_json: str = "-"
metrics_text: str = "-"
rmse_str: str = "-"
r2_str: str = "-"
summary_df = pd.DataFrame()
compare_head = pd.DataFrame()
compare_worst = pd.DataFrame()

# EDA state
raw_df = pd.DataFrame()
raw_loaded: bool = False
info_text: str = ""
missing_df = pd.DataFrame()
num_cols = []
cat_cols = []
x_candidates = []  # X ekseni için birleşik adaylar

# Görselleştirme state
viz_types = [
    "Histogram",
    "Scatter",
    "Bar (Kategori Sayımı)",
    "Bar (Kategoriye Göre Agregasyon)",
    "Line (X-Y)",
    "Boxplot",
    "Pie (Kategori Dağılımı)",
]
viz_type: str = viz_types[0]
x_col: str = ""
y_col: str = ""
agg: str = "mean"
top_k: int = 10
viz_ready: bool = False
viz_type_current: str = ""
viz_df = pd.DataFrame()      # x,y sütunlu genel veri
viz_pie_df = pd.DataFrame()  # label,value sütunlu pie verisi

# ---------- Yardımcılar ----------
def preprocess(df: pd.DataFrame):
    df = df.copy()
    if "smoker" in df.columns:
        df["smoker"] = df["smoker"].map({"yes": 1, "no": 0})
    if "sex" in df.columns:
        df["sex"] = df["sex"].map({"male": 1, "female": 0})
    return df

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
    nums = df.select_dtypes(include=[np.number]).columns.tolist()
    cats = [c for c in df.columns if c not in nums]
    return nums, cats

def tidy_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce")
        else:
            out[c] = out[c].astype(str)
    return out

# ---------- Aksiyonlar ----------
def load_action(state):
    try:
        df = pd.read_csv(state.csv_path)
        state.raw_df = df
        state.raw_loaded = True
        state.info_text = df_info_text(df)
        state.missing_df = missing_summary(df)
        state.num_cols, state.cat_cols = get_columns_by_type(df)

        # X ekseni adayları ve varsayılan seçimler
        state.x_candidates = state.num_cols + state.cat_cols
        state.x_col = state.x_candidates[0] if state.x_candidates else ""
        state.y_col = (state.num_cols[1] if len(state.num_cols) > 1
                       else (state.num_cols[0] if state.num_cols else ""))

        notify(state, "success", "Veri yüklendi ve özetler çıkarıldı.")
    except Exception as e:
        state.raw_loaded = False
        notify(state, "error", f"Veri yüklenemedi: {e}")

def build_chart_action(state):
    try:
        if not state.raw_loaded or state.raw_df.empty:
            notify(state, "warning", "Önce veriyi yükleyin.")
            state.viz_ready = False
            return

        df = state.raw_df.copy()
        vt = state.viz_type
        state.viz_df = pd.DataFrame()
        state.viz_pie_df = pd.DataFrame()

        if vt == "Histogram":
            if state.x_col and state.x_col in df.columns:
                state.viz_df = pd.DataFrame({"x": df[state.x_col].dropna().values})
            else:
                notify(state, "warning", "Histogram için sayısal bir X seçin.")
                state.viz_ready = False
                return

        elif vt == "Scatter":
            if state.x_col in df.columns and state.y_col in df.columns:
                state.viz_df = pd.DataFrame({"x": df[state.x_col], "y": df[state.y_col]})
            else:
                notify(state, "warning", "Scatter için X ve Y seçin.")
                state.viz_ready = False
                return

        elif vt == "Bar (Kategori Sayımı)":
            if state.x_col in df.columns:
                vc = df[state.x_col].astype(str).value_counts()
                if len(vc) > state.top_k:
                    top = vc.head(state.top_k)
                    other = vc.iloc[state.top_k:].sum()
                    vc = pd.concat([top, pd.Series({"Other": other})])
                state.viz_df = pd.DataFrame({"x": vc.index.astype(str), "y": vc.values})
            else:
                notify(state, "warning", "Kategori kolonu seçin.")
                state.viz_ready = False
                return

        elif vt == "Bar (Kategoriye Göre Agregasyon)":
            if state.x_col in df.columns and state.y_col in df.columns:
                g = df.groupby(state.x_col, dropna=False)[state.y_col].agg(state.agg).sort_values(ascending=False)
                g = g.head(state.top_k)
                state.viz_df = pd.DataFrame({"x": g.index.astype(str), "y": g.values})
            else:
                notify(state, "warning", "Kategori ve sayısal Y seçin.")
                state.viz_ready = False
                return

        elif vt == "Line (X-Y)":
            if state.x_col in df.columns and state.y_col in df.columns:
                state.viz_df = pd.DataFrame({"x": df[state.x_col], "y": df[state.y_col]})
            else:
                notify(state, "warning", "Line için X ve Y seçin.")
                state.viz_ready = False
                return

        elif vt == "Boxplot":
            if state.x_col in df.columns and state.y_col in df.columns:
                sub = df[[state.x_col, state.y_col]].dropna()
                state.viz_df = sub.rename(columns={state.x_col: "x", state.y_col: "y"})
            else:
                notify(state, "warning", "Boxplot için kategori (X) ve sayısal (Y) seçin.")
                state.viz_ready = False
                return

        elif vt == "Pie (Kategori Dağılımı)":
            if state.x_col in df.columns:
                vc = df[state.x_col].astype(str).value_counts()
                if len(vc) > state.top_k:
                    top = vc.head(state.top_k)
                    other = vc.iloc[state.top_k:].sum()
                    vc = pd.concat([top, pd.Series({"Other": other})])
                state.viz_pie_df = pd.DataFrame({"label": vc.index.astype(str), "value": vc.values})
            else:
                notify(state, "warning", "Pie için kategori kolonu seçin.")
                state.viz_ready = False
                return

        state.viz_type_current = vt
        state.viz_ready = True
        notify(state, "success", "Grafik hazır.")
    except Exception as e:
        state.viz_ready = False
        notify(state, "error", f"Görselleştirme hatası: {e}")

def train_action(state):
    try:
        # EDA'da yüklenen veri varsa onu kullan; yoksa csv_path'ı oku
        df = state.raw_df.copy() if state.raw_loaded and not state.raw_df.empty else pd.read_csv(state.csv_path)
        df = preprocess(df)

        features = ["age", "sex", "bmi", "smoker"]
        target = "charges"

        missing = [c for c in features + [target] if c not in df.columns]
        if missing:
            raise ValueError(f"Eksik kolon(lar): {missing}")

        X = np.array(df[features])
        y = np.array(df[target])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=state.test_size, random_state=state.seed
        )

        automl = AutoML()
        automl.fit(
            X_train, y_train,
            task="regression",
            metric="rmse",
            estimator_list=state.estimators,
            seed=state.seed,
            verbose=state.verbose,
            model_history=True,
            time_budget=state.time_budget,
        )

        y_pred_best = automl.predict(X_test)
        mse  = mean_squared_error(y_test, y_pred_best)
        rmse = np.sqrt(mse)
        mae  = mean_absolute_error(y_test, y_pred_best)
        r2   = r2_score(y_test, y_pred_best)

        state.best_estimator = str(automl.best_estimator)
        state.best_config_json = json.dumps(automl.best_config, indent=2)
        state.metrics_text = f"MSE={mse:.2f} | RMSE={rmse:.2f} | MAE={mae:.2f} | R2={r2:.3f}"
        state.rmse_str = f"{rmse:.2f}"
        state.r2_str   = f"{r2:.3f}"

        # Per-estimator özet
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

        state.summary_df = tidy_df(pd.DataFrame(rows).sort_values("rmse") if rows else pd.DataFrame())

        compare = pd.DataFrame({"Actual": y_test, "Predicted": y_pred_best})
        compare["Error"] = compare["Actual"] - compare["Predicted"]
        compare["AbsError"] = compare["Error"].abs()
        compare["APE(%)"] = 100 * compare["AbsError"] / np.clip(compare["Actual"], 1e-9, None)

        state.compare_head  = tidy_df(compare.head(10))
        state.compare_worst = tidy_df(compare.sort_values("AbsError", ascending=False).head(10))

        state.trained = True
        notify(state, "success", "Eğitim tamamlandı.")
    except Exception as e:
        state.trained = False
        notify(state, "error", f"Hata: {e}")

# ---------- Stil ----------
css = """
.sectionCard {
  background: #0f1722;
  border: 1px solid #1f2a3a;
  border-radius: 16px;
  padding: 18px;
  box-shadow: 0 6px 18px rgba(0,0,0,.25);
  margin-bottom: 14px;
}
.metricCard {
  background: #111a26;
  border: 1px solid #213349;
  border-radius: 16px;
  padding: 18px;
  text-align: center;
  font-size: 18px;
}
.metricCard strong { font-size: 28px; font-weight: 700; letter-spacing: .5px; display:block; }
.primaryBtn > button { background:#e35d6a; border-radius:12px; border:none; }
.primaryBtn > button:hover { filter:brightness(1.05); }
.hint { color:#a7b3c5; font-size:13px; margin:-6px 0 10px 0; }

/* DataGrid görünürlük */
.MuiDataGrid-root .MuiDataGrid-cell,
.MuiDataGrid-root .MuiDataGrid-columnHeaderTitle,
.MuiDataGrid-root .MuiTablePagination-root,
.MuiDataGrid-root .MuiButtonBase-root,
.MuiDataGrid-root svg { color:#e8f0fb !important; fill:#e8f0fb !important; }
.MuiDataGrid-root .MuiDataGrid-columnHeaders { background:#0b1320 !important; border-bottom:1px solid #1f2a3a !important; }
.MuiDataGrid-root .MuiDataGrid-cell { background:#0c1523 !important; border-bottom:1px solid #1f2a3a !important; }
.MuiDataGrid-root .MuiDataGrid-row:nth-child(even) .MuiDataGrid-cell { background:#0e1a2a !important; }
.MuiDataGrid-root .MuiDataGrid-row:hover .MuiDataGrid-cell { background:#142233 !important; }
"""

# ---------- Sayfa ----------
page = r"""
<|{css}|style|>

# Health Insurance Premium • AutoML (FLAML)
Taipy GUI ile FLAML kullanarak EDA + görselleştirme + modelleme.

<|part|class_name=sectionCard|
### 1) Veri Yükleme
<|layout|columns=1 1 1|
<|{csv_path}|input|label=CSV path|placeholder=Health_insurancee.csv|>
<|Veriyi Yükle & İncele|button|on_action=load_action|class_name=primaryBtn|>
|>
|>

<|part|render={raw_loaded}|class_name=sectionCard|
### 2) Missing Value & Info
<|layout|columns=1 1|
**İlk 8 satır**  
<|{raw_df}|table|page_size=8|height=280px|width=100%|rebuild|>

**Özet (df.info)**  
<|{info_text}|text|mode=code|language=txt|height=280px|>
|>

**Missing Value Özeti**  
<|{missing_df}|table|height=260px|width=100%|rebuild|>
|>

<|part|render={raw_loaded}|class_name=sectionCard|
### 3) Görselleştirme
<|layout|columns=1 1|
<|{viz_type}|selector|label=Grafik türü|lov={viz_types}|dropdown|>
<|{top_k}|number|label=Top-K (bar/pie)|min=3|max=50|step=1|>
|>

<|layout|columns=1 1 1|
<|{x_col}|selector|label=X kolonu|lov={x_candidates}|dropdown|>
<|{y_col}|selector|label=Y kolonu (sayısal)|lov={num_cols}|dropdown|>
<|{agg}|selector|label=Agregasyon|lov=mean;sum;median;min;max|dropdown|>
|>

<|Grafiği Oluştur|button|on_action=build_chart_action|class_name=primaryBtn|>

<|part|render={viz_ready and viz_type_current=="Histogram"}|
<|{viz_df}|chart|type=histogram|x=x|height=360px|rebuild|>
|>

<|part|render={viz_ready and viz_type_current=="Scatter"}|
<|{viz_df}|chart|type=scatter|x=x|y=y|height=360px|rebuild|>
|>

<|part|render={viz_ready and viz_type_current=="Bar (Kategori Sayımı)"}|
<|{viz_df}|chart|type=bar|x=x|y=y|height=360px|rebuild|>
|>

<|part|render={viz_ready and viz_type_current=="Bar (Kategoriye Göre Agregasyon)"}|
<|{viz_df}|chart|type=bar|x=x|y=y|height=360px|rebuild|>
|>

<|part|render={viz_ready and viz_type_current=="Line (X-Y)"}|
<|{viz_df}|chart|type=line|x=x|y=y|height=360px|rebuild|>
|>

<|part|render={viz_ready and viz_type_current=="Boxplot"}|
<|{viz_df}|chart|type=box|x=x|y=y|height=360px|rebuild|>
|>

<|part|render={viz_ready and viz_type_current=="Pie (Kategori Dağılımı)"}|
<|{viz_pie_df}|chart|type=pie|labels=label|values=value|height=360px|rebuild|>
|>
|>

<|part|class_name=sectionCard|
### 4) Model Eğitimi
<|layout|columns=1 1 1|
<|{time_budget}|number|label=time_budget (s)|min=10|max=600|step=10|>
<|{test_size}|slider|min=0.1|max=0.5|step=0.05|label=test_size|>
<|{seed}|number|label=seed|min=0|max=9999|step=1|>
|>

<|layout|columns=1 1|
<|{verbose}|selector|label=verbose|lov=0;1;2;3|dropdown|>
<|{estimators}|selector|label=estimator_list|lov={all_estimators}|multiple|dropdown|>
|>

<|EĞİTİMİ BAŞLAT|button|on_action=train_action|class_name=primaryBtn|>
|>

<|part|render={trained}|class_name=sectionCard|
### 5) Sonuçlar

<|layout|columns=1 1 1|
<|**Best Estimator**  \n**{best_estimator}**|text|mode=markdown|class_name=metricCard|>
<|**RMSE**  \n**{rmse_str}**|text|mode=markdown|class_name=metricCard|>
<|**R²**  \n**{r2_str}**|text|mode=markdown|class_name=metricCard|>
|>

**Best Config (JSON)**
<|{best_config_json}|text|mode=code|language=json|height=260px|>

**Tahminciler Özeti (RMSE artan)**
<|{summary_df}|table|height=300px|width=100%|rebuild|>

**Karşılaştırma (İlk 10)**
<|{compare_head}|table|height=300px|width=100%|rebuild|>

**Hata Bazlı En Kötü 10**
<|{compare_worst}|table|height=300px|width=100%|rebuild|>
|>
"""

if __name__ == "__main__":
    Gui(page).run(
        title="Health Insurance AutoML (Taipy)",
        use_reloader=True,
        port=8502
    )