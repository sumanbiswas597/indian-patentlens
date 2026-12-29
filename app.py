"""Indian PatentLens — AI-Powered Patent Classification & Landscape Analysis.
Run: streamlit run app.py
"""
import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

FOLDER = Path(__file__).parent

st.set_page_config(
    page_title="Indian PatentLens — Patent Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# DESIGN SYSTEM — Clean SaaS Light/Adaptive Theme with Deep Slate & Cobalt
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --brand-950: #090d16;
    --brand-900: #0f172a;
    --brand-800: #1e293b;
    --accent:    #2563eb;
    --accent-lt: #eff6ff;
    --accent-bd: #bfdbfe;
    --border:    #e2e8f0;
    --surface:   #ffffff;
    --muted:     #64748b;
    --text:      #0f172a;
    --radius:    14px;
}

html, body, .stApp, input, textarea, button, select {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Clean top bar & page width */
header[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1240px;
}

/* Sidebar polish */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1120 0%, #0f172a 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}
section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}
section[data-testid="stSidebar"] .sidebar-brand {
    padding: 0.4rem 0 1.2rem 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    margin-bottom: 1.2rem;
}
section[data-testid="stSidebar"] .sidebar-brand .logo-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: linear-gradient(135deg, #3b82f6, #1d4ed8);
    color: #fff;
    font-weight: 800;
    font-size: 1rem;
    margin-right: 10px;
    vertical-align: middle;
}
section[data-testid="stSidebar"] .sidebar-brand .brand-name {
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
    vertical-align: middle;
    letter-spacing: -0.02em;
}
section[data-testid="stSidebar"] .sidebar-note {
    background: rgba(59, 130, 246, 0.12);
    border: 1px solid rgba(96, 165, 250, 0.25);
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    font-size: 0.8rem;
    line-height: 1.45;
    color: #bfdbfe;
    margin-top: 1.2rem;
}
section[data-testid="stSidebar"] .sidebar-section-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #64748b;
    margin: 1rem 0 0.4rem 0;
}
section[data-testid="stSidebar"] .nav-stat {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    padding: 0.35rem 0;
    border-bottom: 1px dashed rgba(148, 163, 184, 0.15);
    color: #cbd5e1;
}
section[data-testid="stSidebar"] .nav-stat strong {
    color: #ffffff;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
}

/* Hero Banner */
.hero-wrap {
    position: relative;
    background:
        radial-gradient(600px circle at 92% 15%, rgba(56, 189, 248, 0.22), transparent 55%),
        radial-gradient(500px circle at 10% 95%, rgba(99, 102, 241, 0.18), transparent 55%),
        linear-gradient(135deg, #0b1120 0%, #111d3a 55%, #1e3a8a 100%);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 20px;
    padding: 2.3rem 2.6rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 20px 45px -18px rgba(15, 23, 42, 0.35);
    overflow: hidden;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(186, 230, 253, 0.28);
    color: #bae6fd;
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.9rem;
}
.hero-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #38bdf8;
    display: inline-block;
}
.hero-title {
    color: #ffffff;
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.1;
    margin: 0 0 0.55rem 0;
}
.hero-subtitle {
    color: #cbd5e1;
    font-size: 1.02rem;
    max-width: 680px;
    line-height: 1.55;
    margin: 0;
}
.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 1.2rem;
}
.hero-pill {
    font-size: 0.75rem;
    font-weight: 500;
    color: #e0f2fe;
    background: rgba(15, 23, 42, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.22);
    padding: 0.28rem 0.7rem;
    border-radius: 8px;
}

/* KPI Cards */
.kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.15rem 1.3rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px -10px rgba(15, 23, 42, 0.12);
}
.kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 0.45rem;
}
.kpi-value {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--text);
    line-height: 1.1;
}
.kpi-foot {
    font-size: 0.78rem;
    color: #2563eb;
    font-weight: 500;
    margin-top: 0.4rem;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    background: rgba(148, 163, 184, 0.10);
    padding: 0.35rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.2);
    margin: 1rem 0 1.4rem 0;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 0.55rem 1.15rem;
    font-weight: 600;
    font-size: 0.9rem;
    color: #475569;
    border: none;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #0f172a !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
}

/* Patent Result Cards */
.patent-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid #2563eb;
    border-radius: 12px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 0.95rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}
.patent-card-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    margin-bottom: 0.45rem;
}
.patent-title {
    font-size: 1.03rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.35;
}
.score-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    color: #1d4ed8;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
    white-space: nowrap;
}
.meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.65rem;
}
.meta-chip {
    font-size: 0.73rem;
    font-weight: 500;
    color: #334155;
    background: #f1f5f9;
    padding: 0.18rem 0.55rem;
    border-radius: 6px;
}
.meta-chip.cat {
    background: #e0f2fe;
    color: #0369a1;
    font-weight: 600;
}
.patent-desc {
    font-size: 0.88rem;
    color: #475569;
    line-height: 1.55;
    margin: 0;
}

/* Prediction Banner */
.pred-banner {
    background: linear-gradient(135deg, #eff6ff 0%, #f0f9ff 100%);
    border: 1px solid #bfdbfe;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin: 1rem 0 1.2rem 0;
}
.pred-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #2563eb;
    margin-bottom: 0.25rem;
}
.pred-category {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.02em;
}
.pred-sub {
    font-size: 0.83rem;
    color: #475569;
    margin-top: 0.2rem;
}

/* Section Headers */
.sec-head {
    font-size: 1.12rem;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -0.015em;
    margin: 0.2rem 0 0.75rem 0;
}

/* Form & Inputs */
[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem 1.6rem;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
}
[data-testid="stFormSubmitButton"] button {
    width: 100%;
    padding: 0.72rem 1rem;
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.95rem;
    letter-spacing: 0.01em;
}

/* About cards */
.info-card {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    height: 100%;
}
.info-card h4 {
    margin: 0 0 0.5rem 0;
    font-size: 0.98rem;
    font-weight: 700;
    color: #0f172a;
}
.info-card p, .info-card li {
    font-size: 0.88rem;
    color: #475569;
    line-height: 1.55;
}

/* Footer */
.app-footer {
    margin-top: 3rem;
    padding-top: 1.2rem;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.8rem;
    color: #64748b;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# DATA & MODEL LOADERS
# ---------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    with open(FOLDER / "patentlens_model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    df = pd.read_csv(FOLDER / "indian_patentlens_synthetic.csv")
    df["filing_year"] = pd.to_datetime(df["filing_date"]).dt.year
    return df


@st.cache_resource
def search_index():
    data = load_data()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(
        data["title"].fillna("") + " " + data["abstract"].fillna("") + " " + data["description"].fillna("")
    )
    return vectorizer, matrix


if not (FOLDER / "patentlens_model.pkl").exists():
    st.error("Model file `patentlens_model.pkl` not found in this folder.")
    st.stop()

bundle = load_bundle()
df = load_data()
model = bundle["model"]
results_df = bundle["results"].copy()
svm_acc = results_df.set_index("Model").loc["Linear SVM", "Accuracy"]

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <span class="logo-mark">IP</span>
        <span class="brand-name">Indian PatentLens</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Workspace Snapshot</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="nav-stat"><span>Records</span><strong>{len(df):,}</strong></div>
    <div class="nav-stat"><span>Families</span><strong>{df['patent_family_id'].nunique():,}</strong></div>
    <div class="nav-stat"><span>Categories</span><strong>{df['technology_category'].nunique()}</strong></div>
    <div class="nav-stat"><span>Filing Span</span><strong>{df['filing_year'].min()}–{df['filing_year'].max()}</strong></div>
    <div class="nav-stat"><span>Classifier</span><strong>Linear SVM</strong></div>
    <div class="nav-stat"><span>CV Accuracy</span><strong>{svm_acc:.1%}</strong></div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Pipeline Architecture</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.8rem; color:#94a3b8; line-height:1.6;">
        1. Title + Abstract ingestion<br>
        2. TF-IDF (unigrams &amp; bigrams)<br>
        3. Linear SVM classification<br>
        4. Cosine similarity search
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-note">
        <strong>Academic Demo Notice</strong><br>
        Built exclusively on <strong>synthetic patent data</strong>. Not intended for legal advice, prior-art clearance, or real patent filings.
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# HERO HEADER
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class="hero-wrap">
    <div class="hero-badge"><span class="hero-dot"></span> Academic ML &amp; NLP Research Platform</div>
    <h1 class="hero-title">Indian PatentLens</h1>
    <p class="hero-subtitle">
        AI-powered patent classification, semantic prior-art search, and technology landscape analytics across eight core innovation domains.
    </p>
    <div class="hero-pills">
        <span class="hero-pill">TF-IDF + Linear SVM</span>
        <span class="hero-pill">8 Technology Sectors</span>
        <span class="hero-pill">{len(df):,} Synthetic Records</span>
        <span class="hero-pill">Leakage-Free Validation</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# KPI ROW
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Patent Records</div>
        <div class="kpi-value">{len(df):,}</div>
        <div class="kpi-foot">Synthetic corpus (IN)</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Patent Families</div>
        <div class="kpi-value">{df['patent_family_id'].nunique():,}</div>
        <div class="kpi-foot">Grouped disclosures</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Tech Categories</div>
        <div class="kpi-value">{df['technology_category'].nunique()}</div>
        <div class="kpi-foot">Balanced domain classes</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">SVM Accuracy</div>
        <div class="kpi-value">{svm_acc:.1%}</div>
        <div class="kpi-foot">5-fold unseen sub-topics</div>
    </div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab_search, tab_classify, tab_landscape, tab_model, tab_about = st.tabs([
    "Search & Discovery",
    "Patent Classifier",
    "Landscape Analytics",
    "Model Evaluation",
    "Methodology & About",
])

# === TAB 0: SEARCH ===
with tab_search:
    st.markdown('<div class="sec-head">Semantic Patent Search</div>', unsafe_allow_html=True)
    st.caption("Query inventions by keywords or technical concepts to discover the closest synthetic patent families.")

    scol1, scol2 = st.columns([4, 1])
    with scol1:
        query = st.text_input(
            "Search query",
            placeholder="e.g. solar panel dust cleaning, CRISPR biosensor, drone crop spraying",
            label_visibility="collapsed",
        )
    with scol2:
        top_k = st.selectbox("Results", [5, 10, 15], index=0, label_visibility="collapsed")

    # Quick example chips
    st.caption("Try: `solar panel cleaning` · `wearable ECG monitor` · `5G beamforming` · `drug delivery liposome`")

    if query.strip():
        vectorizer, matrix = search_index()
        q_vec = vectorizer.transform([query])
        scores = pd.Series((matrix @ q_vec.T).toarray().ravel(), index=df.index)
        found = (
            df.assign(match=scores)
            .query("match >= 0.05")
            .sort_values("match", ascending=False)
            .drop_duplicates("patent_family_id")
        )

        if found.empty:
            st.warning("No related patent records matched your query. Try broader English technical keywords.")
        else:
            votes = found.head(10).groupby("technology_category")["match"].sum()
            top_cat = votes.idxmax()
            st.markdown(f"""
            <div class="pred-banner">
                <div class="pred-eyebrow">Similarity-Weighted Suggested Category</div>
                <div class="pred-category">{top_cat}</div>
                <div class="pred-sub">Found {len(found):,} matching patent families · Displaying top {min(top_k, len(found))} results</div>
            </div>
            """, unsafe_allow_html=True)

            for _, row in found.head(top_k).iterrows():
                st.markdown(f"""
                <div class="patent-card">
                    <div class="patent-card-top">
                        <div class="patent-title">{row['title']}</div>
                        <span class="score-pill">Similarity {row['match']:.2f}</span>
                    </div>
                    <div class="meta-row">
                        <span class="meta-chip cat">{row['technology_category']}</span>
                        <span class="meta-chip">{row['patent_id']}</span>
                        <span class="meta-chip">Family: {row['patent_family_id']}</span>
                        <span class="meta-chip">Filed: {row['filing_date']}</span>
                        <span class="meta-chip">{row['applicant_type']}</span>
                    </div>
                    <p class="patent-desc">{row['abstract']}</p>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("Enter a technical phrase above to run TF-IDF cosine similarity search across the corpus.")

# === TAB 1: CLASSIFY ===
with tab_classify:
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown('<div class="sec-head">Classify a New Patent Disclosure</div>', unsafe_allow_html=True)
        with st.form("classify_form"):
            title = st.text_input(
                "Patent Title",
                placeholder="Autonomous Solar Panel Electrostatic Dust Removal System",
            )
            abstract = st.text_area(
                "Technical Abstract",
                height=210,
                placeholder="Describe the technical problem, core architecture, components, and expected operational improvements...",
            )
            submitted = st.form_submit_button("Run Classification", type="primary")

    with right:
        st.markdown('<div class="sec-head">Classification Output</div>', unsafe_allow_html=True)
        if submitted:
            text = f"{title} {abstract}".strip()
            if not text or model[0].transform([text]).nnz == 0:
                st.warning("Please enter valid English technical text describing the invention.")
            else:
                dec_scores = pd.Series(model.decision_function([text])[0], index=model.classes_)
                top = dec_scores.sort_values(ascending=False).head(3)
                top_df = top.round(3).rename_axis("Category").reset_index(name="Score")

                st.markdown(f"""
                <div class="pred-banner">
                    <div class="pred-eyebrow">Predicted Technology Category</div>
                    <div class="pred-category">{top.index[0]}</div>
                    <div class="pred-sub">Linear SVM decision score: <strong>{top.iloc[0]:.3f}</strong> (relative margin, not probability)</div>
                </div>
                """, unsafe_allow_html=True)

                chart = (
                    alt.Chart(top_df)
                    .mark_bar(cornerRadiusEnd=6, color="#2563eb", height=26)
                    .encode(
                        x=alt.X("Score:Q", title="Decision Margin Score"),
                        y=alt.Y("Category:N", sort="-x", title=None),
                        tooltip=["Category", "Score"],
                    )
                    .properties(height=150)
                )
                st.altair_chart(chart, use_container_width=True)
                st.dataframe(top_df, hide_index=True, use_container_width=True)
        else:
            st.markdown("""
            <div class="info-card">
                <h4>How predictions work</h4>
                <p>Enter a patent title and abstract on the left to classify it into one of eight technology domains using the trained <strong>TF-IDF + Linear SVM</strong> pipeline.</p>
                <p style="margin-bottom:0;"><strong>Note:</strong> IPC codes and description fields are excluded from the classifier to prevent label leakage.</p>
            </div>
            """, unsafe_allow_html=True)

# === TAB 2: LANDSCAPE ===
with tab_landscape:
    st.markdown('<div class="sec-head">Patent Landscape Explorer</div>', unsafe_allow_html=True)
    categories = sorted(df["technology_category"].unique())
    fcol1, fcol2 = st.columns([3, 1])
    with fcol1:
        chosen = st.multiselect("Filter Technology Categories", categories, default=categories)
    with fcol2:
        year_range = st.slider(
            "Filing Year Range",
            int(df["filing_year"].min()),
            int(df["filing_year"].max()),
            (int(df["filing_year"].min()), int(df["filing_year"].max())),
        )

    view = df[
        (df["technology_category"].isin(chosen))
        & (df["filing_year"].between(year_range[0], year_range[1]))
    ]

    if view.empty:
        st.warning("No records match the current filter selection.")
    else:
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown("**Filings Over Time by Category**")
            yearly = (
                view.groupby(["filing_year", "technology_category"])
                .size()
                .reset_index(name="Count")
            )
            line_chart = (
                alt.Chart(yearly)
                .mark_line(point=True, strokeWidth=2.5)
                .encode(
                    x=alt.X("filing_year:O", title="Filing Year"),
                    y=alt.Y("Count:Q", title="Synthetic Filings"),
                    color=alt.Color("technology_category:N", title="Category",
                                    legend=alt.Legend(orient="bottom", columns=2)),
                    tooltip=["filing_year", "technology_category", "Count"],
                )
                .properties(height=360)
            )
            st.altair_chart(line_chart, use_container_width=True)

        with g2:
            st.markdown("**Applicant Mix by Category**")
            app_df = (
                view.groupby(["technology_category", "applicant_type"])
                .size()
                .reset_index(name="Count")
            )
            bar_chart = (
                alt.Chart(app_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("technology_category:N", title=None, sort="-x"),
                    x=alt.X("Count:Q", title="Patent Records"),
                    color=alt.Color("applicant_type:N", title="Applicant Type",
                                    scale=alt.Scale(range=["#1e3a8a", "#2563eb", "#60a5fa"]),
                                    legend=alt.Legend(orient="bottom")),
                    tooltip=["technology_category", "applicant_type", "Count"],
                )
                .properties(height=360)
            )
            st.altair_chart(bar_chart, use_container_width=True)

        dcol1, dcol2 = st.columns([3, 1])
        with dcol1:
            st.caption(f"Showing **{len(view):,}** filtered synthetic records across **{view['patent_family_id'].nunique():,}** patent families.")
        with dcol2:
            st.download_button(
                "Export Filtered CSV",
                view.to_csv(index=False),
                "filtered_indian_patentlens.csv",
                "text/csv",
                use_container_width=True,
            )

# === TAB 3: MODEL EVALUATION ===
with tab_model:
    st.markdown('<div class="sec-head">Model Comparison (5-Fold CV on Unseen Sub-Topics)</div>', unsafe_allow_html=True)
    st.dataframe(
        results_df.style.format({c: "{:.3f}" for c in results_df.select_dtypes("number").columns}),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown('<div class="sec-head" style="margin-top:1.4rem;">Linear SVM Confusion Matrix</div>', unsafe_allow_html=True)
    long = (
        bundle["confusion"]
        .rename_axis("Actual")
        .reset_index()
        .melt("Actual", var_name="Predicted", value_name="Count")
    )
    max_cnt = long["Count"].max()
    base = alt.Chart(long).encode(
        x=alt.X("Predicted:N", axis=alt.Axis(labelAngle=-28, labelLimit=200)),
        y=alt.Y("Actual:N", axis=alt.Axis(labelLimit=200)),
    )
    heat = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), title="Records"),
        tooltip=["Actual", "Predicted", "Count"],
    )
    numbers = base.mark_text(fontWeight="bold", fontSize=12).encode(
        text="Count:Q",
        color=alt.condition(
            f"datum.Count > {max_cnt * 0.5}",
            alt.value("white"),
            alt.value("#0f172a"),
        ),
    )
    st.altair_chart((heat + numbers).properties(height=500), use_container_width=True)

# === TAB 4: ABOUT ===
with tab_about:
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown("""
        <div class="info-card">
            <h4>Technical Pipeline</h4>
            <ul>
                <li><strong>Classification:</strong> Title + Abstract &rarr; TF-IDF (unigrams &amp; bigrams) &rarr; Linear SVM.</li>
                <li><strong>Leakage Prevention:</strong> IPC codes and description fields are excluded from model training because descriptions reference the target label.</li>
                <li><strong>Semantic Search:</strong> Independent TF-IDF cosine index across title, abstract, and description, grouped by patent family ID.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with a2:
        st.markdown("""
        <div class="info-card">
            <h4>Scope &amp; Limitations</h4>
            <ul>
                <li>All <strong>2,000 records are synthetic</strong> and generated strictly for academic ML/NLP experimentation.</li>
                <li>Landscape trends do not reflect official Indian Patent Office (CGPDTM) filings.</li>
                <li>The classifier operates in a closed-set 8-class regime and always assigns one of the eight categories.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------
st.markdown("""
<div class="app-footer">
    <span><strong>Indian PatentLens</strong> &middot; Academic Machine Learning &amp; NLP Research</span>
    <span>Synthetic Dataset &middot; Not for Legal Decisions</span>
</div>
""", unsafe_allow_html=True)