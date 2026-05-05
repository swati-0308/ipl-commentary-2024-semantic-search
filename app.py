#!/usr/bin/env python3
"""
IPL Commentary Semantic Search — Streamlit Dashboard
Run:  streamlit run app.py
"""

import os
import re
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

# ─── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="IPL Commentary Search",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
body { font-family: 'Segoe UI', sans-serif; }

/* Dark IPL blue sidebar */
[data-testid="stSidebar"] {
    background-color: #0f1b4c;
}

/* White text for labels, markdown, headings */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stSlider label {
    color: #ffffff !important;
}

/* Keep input fields readable: dark text on light background */
[data-testid="stSidebar"] input {
    color: #1a1a2e !important;
    background-color: #ffffff !important;
}

/* Selectbox: dark text inside the box so selection is visible */
[data-testid="stSidebar"] [data-baseweb="select"] {
    background-color: #ffffff !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #1a1a2e !important;
}

/* Show dropdown arrow clearly */
[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: #1a1a2e !important;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.2);
}

.card {
    border: 1px solid #dee2e6;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 12px;
    background: #f8f9fa;
}
.card-title { font-weight: 700; font-size: 0.95rem; color: #1a1a2e; margin-bottom: 4px; }
.tag {
    display: inline-block;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 4px;
}
.tag-wicket  { background: #e63946; color: white; }
.tag-six     { background: #2a9d8f; color: white; }
.tag-four    { background: #457b9d; color: white; }
.tag-dot     { background: #6c757d; color: white; }
.tag-pp      { background: #f4a261; color: white; }
.tag-death   { background: #e76f51; color: white; }
.highlight   { background: #fff3cd; font-weight: 600; border-radius: 3px; padding: 0 2px; }
.metric-box  { text-align: center; padding: 8px; background: #e9ecef;
               border-radius: 8px; margin: 4px; }
</style>
""", unsafe_allow_html=True)

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR / "Data"

# ─── Download IPL logo if not cached locally ──────────────────────────────────
LOGO_PATH = BASE_DIR / "ipl_logo.png"
if not LOGO_PATH.exists():
    try:
        import urllib.request
        urllib.request.urlretrieve(
            "https://documents.iplt20.com/ipl/assets/images/ipl-logo-new-old.png",
            str(LOGO_PATH)
        )
    except Exception:
        LOGO_PATH = None  # silently skip if download fails

# ─── Load data ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    enriched = DATA_DIR / "ipl_commentary_enriched.csv"
    cleaned  = DATA_DIR / "ipl_commentary_cleaned.csv"
    path = enriched if enriched.exists() else cleaned
    df = pd.read_csv(path).reset_index(drop=True)
    if "over_number" not in df.columns:
        df["over_number"]       = df["over"].apply(lambda x: int(float(x)))
        df["ball_number"]       = df["over"].apply(lambda x: round((float(x) - int(float(x))) * 10))
        df["is_powerplay"]      = df["over_number"] < 6
        df["is_middle_overs"]   = df["over_number"].between(6, 15)
        df["is_death_over"]     = df["over_number"] >= 16
        df["is_last_two_overs"] = df["over_number"] >= 18
    return df

df = load_data()
corpus = df["search_text"].tolist()

# ─── Load models ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Building BM25 index...")
def load_bm25():
    from rank_bm25 import BM25Okapi
    pkl = DATA_DIR / "bm25_tokenized.pkl"
    if pkl.exists():
        with open(pkl, "rb") as f:
            tok = pickle.load(f)
    else:
        tok = [doc.lower().split() for doc in corpus]
    return BM25Okapi(tok)

@st.cache_resource(show_spinner="Loading Sentence-BERT + FAISS...")
def load_dense():
    import faiss
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embed_path = DATA_DIR / "corpus_embeddings.npy"
    if embed_path.exists():
        emb = np.load(str(embed_path)).astype(np.float32)
    else:
        emb = model.encode(corpus, batch_size=256, normalize_embeddings=True,
                           show_progress_bar=False).astype(np.float32)
        np.save(str(embed_path), emb)
    dim = emb.shape[1]
    idx = faiss.IndexFlatIP(dim)
    idx.add(emb)
    return model, idx

@st.cache_resource(show_spinner="Loading CrossEncoder reranker...")
def load_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

bm25 = load_bm25()
sbert_model, faiss_index = load_dense()
cross_encoder = load_reranker()

# ─── Retrieval functions ─────────────────────────────────────────────────────
def _bm25(query, top_k):
    scores = bm25.get_scores(query.lower().split())
    idxs = np.argsort(scores)[::-1][:top_k]
    return list(idxs), scores[idxs]

def _dense(query, top_k):
    q_emb = sbert_model.encode([query], normalize_embeddings=True).astype(np.float32)
    scores, idxs = faiss_index.search(q_emb, top_k)
    return list(idxs[0]), list(scores[0])

def _hybrid(query, top_k, pool=150, k_rrf=60):
    b_idxs, _ = _bm25(query, pool)
    d_idxs, _ = _dense(query, pool)
    rrf = {}
    for r, i in enumerate(b_idxs): rrf[i] = rrf.get(i, 0) + 1/(k_rrf+r+1)
    for r, i in enumerate(d_idxs): rrf[i] = rrf.get(i, 0) + 1/(k_rrf+r+1)
    sorted_idxs = sorted(rrf, key=lambda x: rrf[x], reverse=True)[:top_k]
    return sorted_idxs, [rrf[i] for i in sorted_idxs]

def _hybrid_rerank(query, top_k, pool=100):
    cand_idxs, _ = _hybrid(query, pool)
    texts = [corpus[i] for i in cand_idxs]
    scores = cross_encoder.predict([(query, t) for t in texts], show_progress_bar=False)
    ranked = sorted(zip(cand_idxs, scores), key=lambda x: x[1], reverse=True)
    idxs   = [i for i, _ in ranked[:top_k]]
    scrs   = [s for _, s in ranked[:top_k]]
    return idxs, scrs

METHODS = {
    "BM25 (Lexical)":    _bm25,
    "Dense (SBERT)":     _dense,
    "Hybrid (RRF)":      _hybrid,
    "Hybrid + Reranker": _hybrid_rerank,
}

# ─── Helpers ─────────────────────────────────────────────────────────────────
def highlight_query(text, query):
    words = re.findall(r"\w+", query.lower())
    for w in words:
        if len(w) < 3:
            continue
        text = re.sub(f"({re.escape(w)})", r'<span class="highlight">\1</span>',
                      text, flags=re.IGNORECASE)
    return text

def event_tags(row):
    tags = []
    if row.get("isWicket"):                    tags.append('<span class="tag tag-wicket">WICKET</span>')
    if row.get("runs") == 6:                   tags.append('<span class="tag tag-six">SIX</span>')
    elif row.get("runs") == 4:                 tags.append('<span class="tag tag-four">FOUR</span>')
    elif row.get("runs") == 0 and not row.get("isWicket"): tags.append('<span class="tag tag-dot">DOT</span>')
    if row.get("is_powerplay"):                tags.append('<span class="tag tag-pp">POWERPLAY</span>')
    elif row.get("is_death_over"):             tags.append('<span class="tag tag-death">DEATH</span>')
    return " ".join(tags)

def apply_filters(result_df, filter_event, over_range, match_filter):
    fdf = result_df.copy()

    # Match filter
    if match_filter != "All Matches":
        fdf = fdf[fdf["match"] == match_filter]

    # Over range filter (user-facing 1-20, stored as 0-indexed)
    over_min = over_range[0] - 1
    over_max = over_range[1] - 1
    if over_range != (1, 20):
        fdf = fdf[fdf["over_number"].between(over_min, over_max)]

    # Event filter
    if filter_event == "Wicket":  fdf = fdf[fdf["isWicket"].astype(bool)]
    elif filter_event == "Six":   fdf = fdf[fdf["runs"] == 6]
    elif filter_event == "Four":  fdf = fdf[fdf["runs"] == 4]
    elif filter_event == "Dot":   fdf = fdf[(fdf["runs"] == 0) & ~fdf["isWicket"].astype(bool)]

    return fdf

# ─── Sidebar ─────────────────────────────────────────────────────────────────
if LOGO_PATH and Path(LOGO_PATH).exists():
    st.sidebar.image(str(LOGO_PATH), width=200)
st.sidebar.markdown("**IPL 2024 — Ball-by-Ball Commentary**")
st.sidebar.markdown(f"`{len(df):,}` deliveries across all matches")
st.sidebar.markdown("---")

method = st.sidebar.radio("Retrieval method", list(METHODS.keys()), index=2)
top_k  = st.sidebar.slider("Results to show", 5, 30, 10)

st.sidebar.markdown("---")
st.sidebar.markdown("**Filters**")

match_options = ["All Matches"] + sorted(df["match"].unique().tolist())
match_filter = st.sidebar.selectbox("Match", match_options)

filter_event = st.sidebar.selectbox(
    "Event type", ["All", "Wicket", "Six", "Four", "Dot"]
)
over_range = st.sidebar.slider("Over range", 1, 20, (1, 20))
player_filter = st.sidebar.text_input("Player name filter", placeholder="e.g. Kohli")

# ─── Main area ───────────────────────────────────────────────────────────────
st.title("🏏 IPL 2024 Commentary — Semantic Search")
st.markdown(
    "Search ball-by-ball commentary using **BM25**, **Dense (SBERT)**, "
    "**Hybrid RRF**, or **Hybrid + CrossEncoder Reranking**."
)

examples = [
    "yorker wicket Bumrah death over",
    "Russell big six last over",
    "Kohli cover drive boundary",
    "stunning catch at long on",
    "Chahal wrong-un dismissal",
    "dot ball maiden powerplay",
]
st.markdown("**Examples:** " + "  ·  ".join(f"`{e}`" for e in examples))

query = st.text_input("🔍 Enter your query:", placeholder="e.g. yorker wicket Bumrah death over",
                      key="search_query")

# ─── Search ──────────────────────────────────────────────────────────────────
if query.strip():
    with st.spinner(f"Searching with {method} ..."):
        retrieve_fn = METHODS[method]
        idxs, scores = retrieve_fn(query, top_k * 4)   # over-fetch, then filter

    result_df = df.iloc[idxs].copy()
    result_df["_score"] = scores

    # Apply sidebar filters
    result_df = apply_filters(result_df, filter_event, over_range, match_filter)

    # Normalise scores to 0–100 for display
    if len(result_df) > 0:
        s = result_df["_score"].values.astype(float)
        s_min, s_max = s.min(), s.max()
        result_df["_score_pct"] = ((s - s_min) / (s_max - s_min) * 100) if s_max > s_min else np.full(len(s), 100.0)
    else:
        result_df["_score_pct"] = []

    # Player filter
    if player_filter.strip():
        pf = player_filter.strip().lower()
        mask = (result_df["batsmanName"].str.lower().str.contains(pf, na=False) |
                result_df["bowlerName"].str.lower().str.contains(pf, na=False))
        result_df = result_df[mask]

    result_df = result_df.head(top_k)

    # ── Summary stats ─────────────────────────────────────────────────────────
    n = len(result_df)
    n_wkt = int(result_df["isWicket"].astype(bool).sum())
    n_six = int((result_df["runs"] == 6).sum())
    n_four= int((result_df["runs"] == 4).sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Results shown", n)
    col2.metric("Wickets", n_wkt)
    col3.metric("Sixes", n_six)
    col4.metric("Fours", n_four)

    # ── CSV Export ────────────────────────────────────────────────────────────
    export_cols = ["match", "over", "batsmanName", "bowlerName",
                   "runs", "isWicket", "isBoundary", "commentary"]
    csv_data = result_df[export_cols].to_csv(index=False)
    st.download_button(
        label="⬇️ Download results as CSV",
        data=csv_data,
        file_name="ipl_search_results.csv",
        mime="text/csv",
    )

    st.markdown(f"---")

    # ── Result cards ──────────────────────────────────────────────────────────
    if n == 0:
        st.warning("No results found for this query + filter combination. Try relaxing the filters.")
    else:
        for _, row in result_df.iterrows():
            comm_highlighted = highlight_query(str(row.get("commentary", "")), query)
            tags_html = event_tags(row)
            match_short = str(row.get("match", "")).split(" vs ")
            match_str = " vs ".join(m.strip()[:25] for m in match_short)[:55] if len(match_short) > 1 else match_short[0][:55]
            score_pct  = row.get("_score_pct", 0)
            score_color = "#2a9d8f" if score_pct >= 70 else "#e9c46a" if score_pct >= 40 else "#e76f51"

            card_html = f"""
<div class="card">
  <div class="card-title">
    Over {row.get('over', '')} &nbsp;|&nbsp;
    <b>{row.get('batsmanName','')}</b> vs <b>{row.get('bowlerName','')}</b>
    &nbsp;&nbsp;{tags_html}
    <span style="float:right; background:{score_color}; color:white; border-radius:4px;
                 padding:2px 8px; font-size:0.72rem; font-weight:700;">
      {score_pct:.0f}% match
    </span>
  </div>
  <div style="font-size:0.78rem; color:#6c757d; margin-bottom:6px;">
    {match_str}
  </div>
  <div style="font-size:0.88rem; color:#212529; line-height:1.5;">
    {comm_highlighted}
  </div>
</div>"""
            st.markdown(card_html, unsafe_allow_html=True)

else:
    st.info("Type a query above to search through IPL 2024 ball-by-ball commentary.")

# ─── Metrics comparison tab ───────────────────────────────────────────────────
with st.expander("📊 View pre-computed evaluation metrics (run evaluation.ipynb first)"):
    eval_png = BASE_DIR / "eval_comparison.png"
    if eval_png.exists():
        st.image(str(eval_png), caption="Method comparison across P@5, P@10, Recall@10, NDCG@10, MRR, MAP@10")
    else:
        st.info("Run `evaluation.ipynb` first to generate `eval_comparison.png`.")

    st.markdown("""
**How to read these metrics**

- **P@10** — out of the top 10 results, what fraction is actually relevant?
- **NDCG@10** — does the system put the most relevant results at the top?
- **MRR** — how many results do you have to read before hitting a relevant one?
- **MAP@10** — overall precision-recall quality across all test queries.

A good system scores higher on all metrics than the BM25 baseline.
""")

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#aaa; font-size:0.78rem;'>"
    "IPL 2024 Commentary Search &nbsp;|&nbsp; "
    "BM25 + SBERT + RRF + CrossEncoder Reranking</div>",
    unsafe_allow_html=True
)
