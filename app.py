"""Heart Atlas • run with streamlit run app.py."""
import pandas as pd
import plotly.express as px
import streamlit as st

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Notebook plots can run on a server without a display.
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
FEATURES = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal".split()
CODES = "sex cp fbs restecg exang slope ca thal".split()

st.set_page_config(page_title="Heart Atlas | Midhun M B", page_icon="🫀", layout="wide")
RED, SLATE, PAPER, INK = "#B31E3E", "#596878", "#FFFFFF", "#30252A"
OUTCOME = {0: "Disease recorded", 1: "No disease recorded"}
COLORS = {OUTCOME[0]: RED, OUTCOME[1]: SLATE}
NAMES = dict(zip(FEATURES, [
    "Age (years)", "Sex in record", "Type of chest pain", "Resting blood pressure (mmHg)",
    "Cholesterol (mg/dL)", "Fasting blood sugar above 120 mg/dL?", "Resting ECG result",
    "Highest heart rate during exercise (beats/min)", "Angina during exercise?",
    "ST depression on exercise ECG", "ST segment direction during exercise",
    "Major vessels visible on imaging", "Blood flow scan result"
]))
OPTIONS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {0: "No chest pain", 1: "Atypical angina", 2: "Non-anginal chest pain", 3: "Typical angina"},
    "fbs": {0: "No", 1: "Yes"}, "exang": {0: "No", 1: "Yes"},
    "restecg": {0: "Signs of left ventricular thickening", 1: "Normal ECG", 2: "ST or T wave changes"},
    "slope": {0: "Slopes downward", 1: "Flat", 2: "Slopes upward"},
    "ca": {0: "None visible", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels", 4: "Not recorded"},
    "thal": {0: "Not recorded", 1: "Fixed blood flow defect", 2: "Normal blood flow", 3: "Reversible blood flow defect"}
}
PAGES = ["Home", "Data Explorer", "Insights", "Prediction", "Model Performance", "About"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap');
.stApp {font-family:'DM Sans',Arial,sans-serif}
.block-container {max-width:1350px;padding-top:3rem;padding-bottom:3rem}
[data-testid="stSidebar"] {border-right:1px solid #E8D6DB}
.brand {font-weight:700; font-size:1.35rem;letter-spacing:-.04em;margin-bottom:1.4rem}
.brand span {color:#B31E3E}
.hero {position:relative;overflow:hidden;isolation:isolate;display:flex;align-items:center;
min-height:285px;padding:clamp(1.5rem,4vw,4rem);border:1px solid #8A1831;border-radius:22px;
background:radial-gradient(ellipse at 85% 50%,#BE304F 0%,transparent 58%),linear-gradient(115deg,#61162B,#991A3C);margin-bottom:18px}
.hero h1 {font-family:'Instrument Serif',Georgia,serif;color:#FFFFFF;font-size:clamp(3rem,6vw,6rem);font-weight:400;letter-spacing:-.045em;padding:0;line-height:1.05}
.hero h1 i {color:#FFCFD8}.intro {max-width:49%;z-index:1}
.intro p {color:#FFF2F4;font-size:1.06rem;line-height:1.5;margin:.9rem 0 0}
.trace {position:absolute;right:1%;width:47%;height:auto}
[data-testid="stMetric"],.result {border:1px solid #E8D6DB;border-radius:16px;padding:16px 20px;
background:linear-gradient(120deg,#FFFFFF,#FFF5F6);color:#30252A;box-shadow:0 8px 20px #60182D12;transition:transform .2s}
[data-testid="stMetric"]:hover {transform:translateY(-2px)}
.result {border-left:4px solid #FFCFD8;margin:18px 0}
.result {border-left-color:#B31E3E;background:#FFF6F7;color:#30252A}.result strong {color:#8C1934;font:3rem 'Instrument Serif',Georgia,serif;display:block}
@media(max-width:760px){.hero{display:block;min-height:0}.intro{max-width:100%}.trace{position:static;width:100%;height:95px}.block-container{padding-top:2rem}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style>""", unsafe_allow_html=True)

# The illustration is inline. The gradient and headline render independently of SVG or fonts.
HERO = """
<section class="hero"><div class="intro"><h1>Heart <i>Atlas</i></h1>
<p>Explore the measurements behind a heart dataset, then see how five neighboring records shape a prediction.</p></div>
<svg class="trace" aria-hidden="true" viewBox="0 0 480 220" fill="none">
<defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M20 0H0V20" stroke="#FFFFFF" stroke-opacity=".26"/></pattern></defs>
<rect x="4" y="4" width="472" height="212" rx="16" fill="url(#grid)"/>
<g stroke="#FFE3E8" opacity=".35" stroke-dasharray="3 6"><circle cx="270" cy="110" r="78"/><circle cx="270" cy="110" r="97"/></g>
<path d="M8 127H72Q82 127 90 115T108 127H142L153 137 172 50 188 171 207 125H240Q253 125 261 107T287 125H314L325 132 340 72 354 151 367 127H459" stroke="#FFE6EB" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>
<circle cx="340" cy="72" r="6" fill="#FFFFFF"/><circle cx="340" cy="72" r="12" stroke="#FFFFFF" opacity=".55"/>
</svg></section>"""

@st.cache_resource(show_spinner="Running heart.ipynb and preparing its model...")
def run_notebook(notebook_bytes, csv_bytes):
    # The notebook reads heart.csv by relative name. Start Streamlit in its folder.
    if Path.cwd().resolve() != ROOT:
        raise ValueError(f"Open a terminal in {ROOT} and run streamlit run app.py there.")

    # Only execute the project's own trusted notebook, in cell order.
    notebook = json.loads(notebook_bytes)
    namespace = {"__name__": "__main__"}
    existing_figures = set(plt.get_fignums())
    try:
        for number, cell in enumerate(notebook["cells"], start=1):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                exec(compile(source, f"heart.ipynb cell {number}", "exec"), namespace)
    except Exception as error:
        raise ValueError(f"heart.ipynb stopped at cell {number}: {error}") from error
    finally:
        for figure in set(plt.get_fignums()) - existing_figures:
            plt.close(figure)

    # These variables come directly from the executed notebook.
    actual, predicted = namespace["y_test"], namespace["y_pred"]
    results = {
        "accuracy": accuracy_score(actual, predicted),
        "correct": int((actual == predicted).sum()),
        "total": len(actual),
        "matrix": confusion_matrix(actual, predicted, labels=[0, 1]),
        "report": classification_report(actual, predicted, output_dict=True),
    }
    from io import BytesIO
    raw = pd.read_csv(BytesIO(csv_bytes))
    return raw, namespace["df"], namespace["scaler"], namespace["model"], results


def kpis(items):
    for column, (name, value) in zip(st.columns(len(items)), items):
        column.metric(name, value)

def chart(fig, caption):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_color=INK,
                      margin=dict(l=12, r=16, t=15, b=10), height=310,
                      legend_title_text="", legend=dict(orientation="h", y=1.02, yanchor="bottom"))
    st.plotly_chart(fig, width="stretch", theme=None,
                    config={"displaylogo": False, "responsive": True})
    st.caption(caption)

def home(raw, clean, results):
    st.markdown(HERO, unsafe_allow_html=True)
    kpis([("Source records", f"{len(raw):,}"), ("Clean records", len(clean)),
          ("Input features", len(FEATURES)), ("Test accuracy", f"{results['accuracy']:.2%}")])
    st.subheader("How the prediction works")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("The model compares each new record with five training records after standardizing the 13 inputs. The outcome shared by most of those five records becomes the prediction.")
        st.markdown("Open **Data Explorer** to inspect individual rows, **Insights** to compare groups, or **Prediction** to try an example.")
    with right:
        with st.container(border=True):
            st.markdown("**Reading the result**")
            st.write("The two outcomes refer to coronary artery disease in the reference records. A prediction shows which group an example resembles.")

def explorer(raw, clean):
    st.title("Data Explorer")
    source = st.radio("Dataset version", ["Original", "Cleaned"], horizontal=True)
    df = raw if source == "Original" else clean
    a, b, c = st.columns(3)
    targets = a.multiselect("Recorded outcome", [0, 1], default=[0, 1], format_func=OUTCOME.get)
    sexes = b.multiselect("Sex in record", sorted(df.sex.unique()), default=sorted(df.sex.unique()), format_func=OPTIONS["sex"].get)
    ages = c.slider("Age range", int(df.age.min()), int(df.age.max()),
                    (int(df.age.min()), int(df.age.max())))
    subset = df[df.target.isin(targets) & df.sex.isin(sexes) & df.age.between(*ages)]
    kpis([("Rows in version", len(df)), ("Columns", df.shape[1]), ("Matching rows", len(subset))])
    if subset.empty:
        st.info("No matching rows. Widen the age range or select additional codes.")
    display = subset.replace({**OPTIONS, "target": OUTCOME}).rename(columns={**NAMES, "target": "Recorded outcome"})
    st.dataframe(display, hide_index=True, width="stretch")
    st.download_button("Download filtered CSV (original codes)", subset.to_csv(index=False).encode(),
                       file_name=f"heart_{source.lower()}_filtered.csv", mime="text/csv")
    with st.expander("Column information for this dataset version"):
        st.dataframe(pd.DataFrame({"Field":df.columns, "Description":[NAMES.get(c,"Target class") for c in df],
                                   "Data type":df.dtypes.astype(str).values, "Missing":df.isna().sum().values,
                                   "Unique values":df.nunique().values}), hide_index=True)

def insights(clean):
    st.title("Insights")
    st.write(f"Explore the {len(clean)} records remaining after imputation and duplicate removal.")
    df = clean.assign(Class=clean.target.map(OUTCOME))
    opts = dict(color="Class", color_discrete_map=COLORS, category_orders={"Class":list(OUTCOME.values())})
    a,b = st.columns(2)
    with a:
        st.subheader("Recorded outcomes")
        counts = df.Class.value_counts().rename_axis("Class").reset_index(name="Records")
        chart(px.bar(counts, x="Class", y="Records", text="Records", **opts),
              f"No disease was recorded for {df.target.mean():.1%} of these examples.")
    with b:
        st.subheader("Age distribution")
        chart(px.histogram(df, x="age", nbins=16, barmode="overlay", opacity=.7, labels={"age":"Age (years)"}, **opts),
              f"The median age is {df.age.median():.0f} years, with ages spanning {df.age.min()}–{df.age.max()}.")
    with a:
        st.subheader("Maximum heart rate")
        chart(px.box(df,x="Class",y="thalach",labels={"thalach":"Maximum heart rate"}, **opts),
              "Median maximum heart rate by recorded outcome — " + ", ".join(f"{k}: {v:g}" for k,v in df.groupby("Class").thalach.median().items()) + ".")
    with b:
        st.subheader("Types of chest pain")
        groups = df.groupby(["cp","Class"]).size().reset_index(name="Records")
        groups["cp"] = groups.cp.map(OPTIONS["cp"])
        chart(px.bar(groups,x="cp",y="Records",barmode="group",labels={"cp":"Type of chest pain"}, **opts),
              f"The most frequent category is {OPTIONS['cp'][int(df.cp.mode()[0])].lower()}.")
    with a:
        st.subheader("ST depression by recorded outcome")
        chart(px.violin(df,x="Class",y="oldpeak",box=True,points=False,labels={"oldpeak":"ST depression"}, **opts),
              "Median ST depression by recorded outcome — " + ", ".join(f"{k}: {v:g}" for k,v in df.groupby("Class").oldpeak.median().items()) + ".")
    with b:
        st.subheader("Age and maximum heart rate")
        chart(px.scatter(df,x="age",y="thalach",opacity=.7,hover_data=["cp","oldpeak"],
                         labels={"age":"Age (years)","thalach":"Maximum heart rate"}, **opts),
              f"Age and maximum heart rate have a Pearson correlation of {df.age.corr(df.thalach):.2f} in this sample.")
    st.subheader("Correlation across all fields")
    corr = clean.corr()
    chart(px.imshow(corr, zmin=-1,zmax=1,aspect="auto",color_continuous_scale=[SLATE,PAPER,RED]),
          f"Chest pain code correlates with target at {corr.at['cp','target']:+.2f}. Correlations for coded categories depend on how their numbers were assigned.")

def predict(clean, scaler, model):
    st.title("Prediction")
    st.write("Enter a record using the dataset’s units and category codes. Defaults come from one cleaned example.")
    sample = clean.iloc[0]
    values = {}
    with st.form("record"):
        columns = st.columns(2)
        for idx, name in enumerate(FEATURES):
            field = columns[idx % 2]
            label = NAMES[name]
            series = clean[name]
            if name in CODES:
                options = sorted(series.astype(int).unique().tolist())
                values[name] = field.selectbox(label, options, index=options.index(int(sample[name])), format_func=OPTIONS[name].get)
            elif name in ["age", "thalach"]:
                values[name] = field.slider(label, int(series.min()),int(series.max()),int(sample[name]))
            else:
                values[name] = field.number_input(label,min_value=float(series.min()),max_value=float(series.max()),
                                                  value=float(sample[name]),step=0.1 if name=="oldpeak" else 1.0)
        submitted = st.form_submit_button("Show prediction", type="primary")
    if submitted:
        row = pd.DataFrame([values], columns=scaler.feature_names_in_)
        scaled_row = scaler.transform(row)
        label = int(model.predict(scaled_row)[0])
        votes = round(model.n_neighbors * model.predict_proba(scaled_row).max())
        st.markdown(f'<section class="result"><span>Most similar group</span><strong>{OUTCOME[label]}</strong><span>{votes} of the 5 closest examples had this recorded outcome.</span></section>', unsafe_allow_html=True)
        st.caption("This educational model compares records for coronary artery disease. A clinician would need to evaluate an individual diagnosis.")

def performance(results):
    st.title("Model Performance")
    st.write("Held-out results for the notebook’s 80/20 split · random seed 42 · five nearest neighbors")
    report = results["report"]
    kpis([("Test accuracy",f"{results['accuracy']:.2%}"),("Correct predictions",f"{results['correct']} / {results['total']}"),
          ("Recall for no disease recorded",f"{report['1']['recall']:.0%}")])
    a,b = st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        matrix = results["matrix"]
        chart(px.imshow(matrix,text_auto=True,x=list(OUTCOME.values()),y=list(OUTCOME.values()),
                        labels={"x":"Predicted","y":"Actual","color":"Records"},color_continuous_scale=[PAPER,RED]),
              f"The model missed {matrix[0,1]} records with disease and flagged {matrix[1,0]} records where disease was absent.")
    with b:
        st.subheader("Classification report")
        table = pd.DataFrame(report).T.loc[["0","1","macro avg","weighted avg"]].copy()
        st.dataframe(table.rename(index={"0": OUTCOME[0], "1": OUTCOME[1]}).style.format({"precision":"{:.2f}","recall":"{:.2f}","f1-score":"{:.2f}","support":"{:.0f}"}))
    st.caption("The notebook filled missing values before splitting. Its imputation statistics therefore include the test rows. Scaling used training rows only.")

def about():
    st.title("About Heart Atlas")
    st.subheader("Midhun M B")
    st.markdown("**How the labels were checked**  \n302 distinct measurement profiles matched Cleveland reference records. Uploaded target 0 matched recorded disease and target 1 matched absence. [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)")
    st.write("B.Tech Computer Science & Engineering graduate · Data Science Intern at Luminar Technolab")
    st.markdown("**Project**  \nAn interactive version of my heart classification notebook, including the original cleaning rules, feature order and KNN evaluation.")
    st.markdown("**Technology**  \nPython, Pandas, NumPy, scikit-learn, Streamlit and Plotly.")
    st.markdown("[GitHub · midhunmb7](https://github.com/midhunmb7)　 [LinkedIn · Midhun M B](https://www.linkedin.com/in/midhunmb7)")

def main():
    with st.sidebar:
        st.markdown('<div class="brand"><span>∿</span> Heart Atlas</div>',unsafe_allow_html=True)
        try:
            from streamlit_option_menu import option_menu
        except ImportError:
            page = st.radio("Navigation", PAGES)
        else:
            page = option_menu(None,PAGES,icons=["house","table","bar-chart","activity","speedometer2","person"],
                               styles={"container":{"background-color":"transparent"},"nav-link":{"text-align":"left"},
                                       "nav-link-selected":{"background-color":"#A61D3C","color":PAPER}})
        st.divider()
        st.caption("Midhun M B · Heart classification")
    if page == "About":
        about()
        return
    try:
        raw, clean, scaler, model, results = run_notebook(
            (ROOT / "heart.ipynb").read_bytes(), (ROOT / "heart.csv").read_bytes()
        )
        if page in ["Home","Prediction","Model Performance"]:
            if page == "Prediction":
                predict(clean,scaler,model)
                return
            if page == "Home":
                home(raw,clean,results)
            else:
                performance(results)
        elif page == "Data Explorer":
            explorer(raw,clean)
        else:
            insights(clean)
    except (OSError, ValueError, KeyError, EOFError) as exc:
        st.error(f"Could not load the project: {exc}")
        st.info("Check that heart.ipynb and heart.csv are beside app.py.")

if __name__ == "__main__":
    main()
