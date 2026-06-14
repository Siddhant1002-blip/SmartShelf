import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── must be first ──
st.set_page_config(
    page_title="SmartShelf · Book Recommender",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,700;0,900;1,400&family=DM+Sans:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing:border-box; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }

/* ── WARM LIGHT BACKGROUND ── */
.main, [data-testid="stAppViewContainer"] { background:#faf8f4; }
[data-testid="stHeader"] { background:transparent; }

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background:#1c1917 !important;
    border-right:1px solid #2e2820;
}
[data-testid="stSidebar"] * { color:#d6d0c8 !important; }

/* ── HERO ── */
.hero-wrap {
    background:linear-gradient(135deg,#1c1917 0%,#2d2420 55%,#3b2e1e 100%);
    border-radius:24px;
    padding:52px 56px 48px;
    margin-bottom:32px;
    position:relative; overflow:hidden;
}
.hero-wrap::after {
    content:'';
    position:absolute; top:-80px; right:-60px;
    width:320px; height:320px;
    background:radial-gradient(circle,rgba(205,133,63,0.18) 0%,transparent 68%);
    pointer-events:none;
}
.hero-eyebrow {
    font-size:0.72rem; font-weight:700;
    letter-spacing:0.18em; text-transform:uppercase;
    color:#e8a85a; margin-bottom:14px;
}
.hero-title {
    font-family:'Playfair Display',serif !important;
    font-size:3rem; font-weight:900;
    color:#f0b870 !important;
    margin:0 0 14px; line-height:1.1;
    -webkit-text-fill-color:#f0b870 !important;
}
.hero-title em {
    font-style:italic;
    color:#f0b870 !important;
    -webkit-text-fill-color:#f0b870 !important;
}
.hero-title span {
    color:#f0b870 !important;
    -webkit-text-fill-color:#f0b870 !important;
}
.hero-sub {
    font-size:0.98rem; color:#c8bfb4;
    max-width:500px; line-height:1.7; font-weight:400;
}

/* ── STAT BAR ── */
.stat-row {
    display:flex; gap:0;
    background:white;
    border:1px solid #e8e2d8;
    border-radius:16px; overflow:hidden;
    margin-bottom:32px;
    box-shadow:0 2px 12px rgba(0,0,0,0.06);
}
.stat-cell {
    flex:1; padding:18px 20px;
    background:white; text-align:center;
}
.stat-cell:not(:last-child) { border-right:1px solid #ede8e0; }
.stat-num {
    font-family:'Playfair Display',serif;
    font-size:1.8rem; font-weight:900;
    color:#1c1917; line-height:1; margin-bottom:4px;
}
.stat-lbl {
    font-size:0.7rem; color:#a09890;
    font-weight:600; letter-spacing:0.06em; text-transform:uppercase;
}

/* ── SEARCH AREA ── */
.search-heading {
    font-family:'Playfair Display',serif;
    font-size:1.5rem; font-weight:700;
    color:#1c1917; margin-bottom:6px;
}
.search-sub { font-size:0.85rem; color:#a09890; margin-bottom:18px; }

/* ── INPUT FIELD ── */
.stTextInput>div>div>input {
    background:white !important;
    border:1.5px solid #ddd8d0 !important;
    border-radius:14px !important;
    color:#1c1917 !important;
    font-family:'DM Sans',sans-serif !important;
    font-size:1rem !important;
    padding:14px 18px !important;
}
.stTextInput>div>div>input:focus {
    border-color:#c97d3a !important;
    box-shadow:0 0 0 3px rgba(201,125,58,0.12) !important;
}
.stTextInput>div>div>input::placeholder { color:#c8c0b4 !important; }

/* ── SEARCH BUTTON ── */
div[data-testid="stButton"]>button {
    background:linear-gradient(135deg,#c97d3a,#b86c2a) !important;
    color:white !important;
    border:none !important;
    border-radius:14px !important;
    font-family:'DM Sans',sans-serif !important;
    font-weight:700 !important;
    font-size:0.95rem !important;
    padding:14px 28px !important;
    width:100% !important;
    transition:all 0.2s !important;
}
div[data-testid="stButton"]>button:hover {
    background:linear-gradient(135deg,#d88c4a,#c97d3a) !important;
    transform:translateY(-1px) !important;
    box-shadow:0 6px 20px rgba(201,125,58,0.3) !important;
}

/* ── PILLS ── */
.pill-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
.pill {
    background:white; border:1px solid #e0d8cc;
    color:#7a7068; border-radius:99px;
    padding:5px 14px; font-size:0.78rem; font-weight:500;
}

/* ── MATCHED BOOK HERO ── */
.matched-hero {
    display:flex; gap:26px; align-items:flex-start;
    background:linear-gradient(135deg,#fffbf4,#fff8ee);
    border:1.5px solid #f0e4cc;
    border-radius:20px;
    padding:26px 30px;
    margin-bottom:32px;
    box-shadow:0 4px 20px rgba(201,125,58,0.08);
}
.matched-cover {
    width:110px; height:165px;
    border-radius:10px; overflow:hidden; flex-shrink:0;
    box-shadow:0 10px 32px rgba(0,0,0,0.2);
}
.matched-badge {
    font-size:0.68rem; font-weight:700;
    letter-spacing:0.14em; text-transform:uppercase;
    color:#c97d3a; margin-bottom:8px;
}
.matched-title {
    font-family:'Playfair Display',serif;
    font-size:1.5rem; font-weight:700;
    color:#1c1917; line-height:1.25; margin-bottom:5px;
}
.matched-author {
    font-size:0.9rem; color:#7a7068; margin-bottom:14px;
}
.matched-chips { display:flex; flex-wrap:wrap; gap:8px; }
.chip {
    background:white; border:1px solid #e8e0d4;
    color:#5a5248; border-radius:99px;
    padding:5px 13px; font-size:0.75rem; font-weight:600;
}

/* ── RESULTS HEADING ── */
.results-heading {
    font-family:'Playfair Display',serif;
    font-size:1.3rem; font-weight:700; color:#1c1917;
    border-bottom:2px solid #f0ebe2;
    padding-bottom:12px; margin-bottom:22px;
}

/* ── BOOK CARD ── */
.bcard {
    display:flex; gap:16px;
    background:white;
    border:1px solid #ede8e0;
    border-radius:16px;
    padding:18px 20px;
    margin-bottom:14px;
    transition:all 0.2s;
    position:relative;
    box-shadow:0 2px 8px rgba(0,0,0,0.04);
}
.bcard:hover {
    border-color:#c97d3a;
    box-shadow:0 8px 28px rgba(201,125,58,0.14);
    transform:translateY(-2px);
}
.bcard-rank {
    position:absolute; top:14px; left:14px;
    width:26px; height:26px;
    background:#c97d3a; color:white;
    border-radius:50%; font-size:0.72rem; font-weight:800;
    display:flex; align-items:center; justify-content:center;
    z-index:2;
}
.bcard-cover {
    width:72px; height:108px;
    border-radius:8px; overflow:hidden;
    flex-shrink:0; margin-top:6px;
    box-shadow:0 4px 16px rgba(0,0,0,0.15);
}
.bcard-cover img { width:100%; height:100%; object-fit:cover; display:block; }
.bcard-cover-fb {
    width:100%; height:100%;
    background:linear-gradient(160deg,#f0e8da,#e8dece);
    display:flex; align-items:center; justify-content:center; font-size:1.6rem;
}
.bcard-body { flex:1; padding-top:4px; }
.bcard-title {
    font-family:'Playfair Display',serif;
    font-size:1.02rem; font-weight:700;
    color:#1c1917; line-height:1.3; margin-bottom:4px;
}
.bcard-author { font-size:0.82rem; color:#a09890; margin-bottom:10px; }
.bcard-chips { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:10px; }
.bcard-chip {
    background:#faf8f4; border:1px solid #e8e0d4;
    color:#6a6258; border-radius:99px;
    padding:3px 11px; font-size:0.71rem; font-weight:600;
}
.bcard-bar-label {
    font-size:0.67rem; color:#b8b0a8;
    letter-spacing:0.08em; text-transform:uppercase;
    font-weight:600; margin-bottom:5px;
}
.bcard-bar-bg {
    background:#f0ebe2; border-radius:99px; height:5px; overflow:hidden;
}
.bcard-bar-fill {
    height:100%; border-radius:99px;
    background:linear-gradient(90deg,#c97d3a,#e8a060);
}

/* ── EMPTY STATE ── */
.empty-state { text-align:center; padding:80px 20px; }
.empty-icon { font-size:3.5rem; margin-bottom:18px; }
.empty-title {
    font-family:'Playfair Display',serif;
    font-size:1.45rem; font-weight:700;
    color:#1c1917; margin-bottom:8px;
}
.empty-sub { font-size:0.9rem; color:#a09890; max-width:360px; margin:0 auto; line-height:1.6; }

/* ── ERROR / INFO BOXES ── */
.err {
    background:#fff5f5; border:1px solid #fecaca;
    border-radius:12px; padding:14px 18px;
    color:#991b1b; font-size:0.88rem;
}

/* ── SIDEBAR STYLES ── */
.sb-logo {
    font-family:'Playfair Display',serif;
    font-size:1.4rem; font-weight:900;
    color:#fdf6ec !important; margin-bottom:4px;
}
.sb-logo span { color:#d4924a !important; }
.sb-divider { border:none; border-top:1px solid #2e2820; margin:18px 0; }
.sb-label {
    font-size:0.7rem; font-weight:700;
    letter-spacing:0.1em; text-transform:uppercase;
    color:#5a5248 !important; margin-bottom:8px;
}

/* ── DOWNLOAD BUTTON ── */
[data-testid="stDownloadButton"]>button {
    background:white !important;
    border:1.5px solid #e0d8cc !important;
    color:#7a7068 !important;
    border-radius:12px !important;
    font-size:0.85rem !important;
    padding:10px 20px !important;
}
[data-testid="stDownloadButton"]>button:hover {
    border-color:#c97d3a !important;
    color:#c97d3a !important;
}

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width:6px; }
::-webkit-scrollbar-track { background:#faf8f4; }
::-webkit-scrollbar-thumb { background:#ddd8d0; border-radius:3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():

    # CELL 2: Load dataset
    df = None
    for fname in ["books.csv", "books__3_.csv", "books_cleaned.csv"]:
        if os.path.exists(fname):
            df = pd.read_csv(fname)
            break
    if df is None:
        return None, None

    # CELL 4: Data Preprocessing
    needed = ['title','authors','average_rating',
              'original_publication_year','language_code',
              'ratings_count','image_url']
    df = df[[c for c in needed if c in df.columns]].copy()
    df.dropna(subset=['title','authors'], inplace=True)
    if 'language_code' in df.columns:
        df['language_code'].fillna('unknown', inplace=True)
    if 'original_publication_year' in df.columns:
        df['original_publication_year'].fillna(0, inplace=True)
    df.reset_index(drop=True, inplace=True)

    # CELL 4: Create combined features (title + author)
    df['_combined'] = (
        df['title'].str.lower() + ' ' +
        df['authors'].str.lower() + ' ' +
        df['authors'].str.lower()
    )

    # CELL 5: TF-IDF Vectorization
    tfidf = TfidfVectorizer(
        stop_words='english',
        max_features=5000,
        ngram_range=(1, 2)
    )
    tfidf_matrix = tfidf.fit_transform(df['_combined'])

    # CELL 6: Cosine Similarity
    sim = cosine_similarity(tfidf_matrix)

    # Save for faster reload next time
    try:
        with open("similarity_matrix.pkl","wb") as f: pickle.dump(sim, f)
        with open("tfidf_vectorizer.pkl","wb") as f:  pickle.dump(tfidf, f)
        df.to_csv("books_cleaned.csv", index=False)
    except Exception:
        pass

    return df, sim


# ─────────────────────────────────────────────────────────────
#  RECOMMENDATION ENGINE
# ─────────────────────────────────────────────────────────────
def get_recs(query, df, sim, top_n=5):

    q_raw = query.strip().lower()
    hits  = pd.DataFrame()

    # SEARCH 1: exact match
    hits = df[df['title'].str.lower() == q_raw]

    # SEARCH 2: partial match
    if hits.empty:
        hits = df[df['title'].str.lower().str.contains(q_raw, na=False)]

    if hits.empty:
        return None, None

    idx    = hits.index[0]
    scores = sorted(enumerate(sim[idx]), key=lambda x: x[1], reverse=True)
    top    = scores[1: top_n + 1]
    idxs   = [i for i, _ in top]
    sims   = [round(s, 4) for _, s in top]

    cols = [c for c in ['title','authors','average_rating',
                         'original_publication_year','image_url']
            if c in df.columns]
    res = df.loc[idxs, cols].copy()
    res['similarity_score'] = sims
    res.reset_index(drop=True, inplace=True)
    return res, idx


# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────
def star_html(rating):
    try:
        r = float(rating)
        full  = int(r)
        empty = 5 - full
        return ('★'*full + '☆'*empty +
                f'<span style="color:#5a5248;font-size:0.75rem;margin-left:5px;">{r:.1f}</span>')
    except:
        return '—'

def cover_img(url, width=72, height=108, fallback_emoji="📖"):
    if url and str(url) not in ('nan','None',''):
        return (f'<img src="{url}" width="{width}" height="{height}" '
                f'style="object-fit:cover;border-radius:8px;display:block;" '
                f'onerror="this.style.display=\'none\';'
                f'this.nextSibling.style.display=\'flex\'">'
                f'<div style="display:none;width:{width}px;height:{height}px;'
                f'background:linear-gradient(160deg,#f0e8da,#e4d8c8);'
                f'border-radius:8px;align-items:center;justify-content:center;'
                f'font-size:{width//3}px;">{fallback_emoji}</div>')
    return (f'<div style="width:{width}px;height:{height}px;'
            f'background:linear-gradient(160deg,#f0e8da,#e4d8c8);'
            f'border-radius:8px;display:flex;align-items:center;'
            f'justify-content:center;font-size:{width//3}px;">{fallback_emoji}</div>')

POPULAR = ["The Hunger Games","Harry Potter","Twilight",
           "To Kill a Mockingbird","The Great Gatsby",
           "Percy Jackson","The Hobbit","1984"]


# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sb-logo">Smart<span>Shelf</span></p>',
                unsafe_allow_html=True)
    st.markdown('<p style="font-size:0.8rem;color:#3d3830;margin-top:-6px;">'
                'ML Book Recommendation Engine</p>',
                unsafe_allow_html=True)
    st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)

    st.markdown('<p class="sb-label">Recommendations</p>',
                unsafe_allow_html=True)
    top_n = st.slider("", 1, 20, 5,
                      help="How many similar books to show")

    st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
    st.markdown('<p class="sb-label">Model Details</p>',
                unsafe_allow_html=True)
    st.markdown("""
<div style="font-size:0.8rem;color:#3d3830;line-height:1.9;">
  🗂 Dataset: Goodbooks-10k<br>
  📊 Books: 10,000<br>
  🤖 TF-IDF + Cosine Similarity<br>
  🔍 Content-Based Filtering
</div>""", unsafe_allow_html=True)

    st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
    st.markdown("""
<div style="font-size:0.75rem;color:#2e2820;line-height:1.7;">
  Made by<br>
  <span style="color:#c9a84c;font-weight:600;">Naushika Faridi</span><br>
  <span style="color:#c9a84c;font-weight:600;">Siddhant Bhatt</span>
</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────────────────────────
with st.spinner("Warming up the engine…"):
    df, sim = load_model()

if df is None:
    st.markdown('<div class="err">⚠️ Dataset not found. '
                'Place <code>books.csv</code> in the same folder '
                'as <code>app.py</code> and restart.</div>',
                unsafe_allow_html=True)
    st.stop()

has_images = 'image_url' in df.columns


# ─────────────────────────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero-wrap">
  <div class="hero-eyebrow">✦ ML-Powered Recommendation Engine</div>
  <h1 class="hero-title">
    <span style="color:#fdf6ec;">Find your next</span><br>
    <em style="color:#e8a85a;font-style:italic;">favourite book.</em>
  </h1>
  <p class="hero-sub" style="color:#8a8078;">
    Type a title you love and SmartShelf surfaces the most
    similar books from a library of {len(df):,} titles —
    using TF-IDF vectors and cosine similarity.
  </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  STAT BAR
# ─────────────────────────────────────────────────────────────
avg_r   = f"{df['average_rating'].mean():.2f}" if 'average_rating' in df.columns else "—"
n_auth  = f"{df['authors'].nunique():,}" if 'authors' in df.columns else "—"
st.markdown(f"""
<div class="stat-row">
  <div class="stat-cell">
    <div class="stat-num">{len(df):,}</div>
    <div class="stat-lbl">📖 Books</div>
  </div>
  <div class="stat-cell">
    <div class="stat-num">{avg_r}</div>
    <div class="stat-lbl">⭐ Avg Rating</div>
  </div>
  <div class="stat-cell">
    <div class="stat-num">{n_auth}</div>
    <div class="stat-lbl">✍️ Authors</div>
  </div>
  <div class="stat-cell">
    <div class="stat-num">TF-IDF</div>
    <div class="stat-lbl">🤖 Algorithm</div>
  </div>
  <div class="stat-cell">
    <div class="stat-num">{'✓' if has_images else '—'}</div>
    <div class="stat-lbl">🖼️ Cover Art</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  SEARCH
# ─────────────────────────────────────────────────────────────
st.markdown('<p class="search-heading">Search a Book</p>',
            unsafe_allow_html=True)
st.markdown('<p class="search-sub">Partial titles work — try "hunger" or "potter"</p>',
            unsafe_allow_html=True)

col_in, col_btn = st.columns([5, 1])
with col_in:
    query = st.text_input("",
        placeholder="e.g. The Hunger Games, Harry Potter, Twilight…",
        label_visibility="collapsed", key="search_input")
with col_btn:
    go = st.button("Search →", use_container_width=True)

# popular pills (display only — user copies and searches)
pills_html = "".join(f'<span class="pill">{b}</span>' for b in POPULAR)
st.markdown(f'<div style="margin-top:10px;margin-bottom:4px;'
            f'font-size:0.75rem;color:#3d3830;">Try:</div>'
            f'<div class="pill-row">{pills_html}</div>',
            unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  RESULTS
# ─────────────────────────────────────────────────────────────
if go or query:
    if not query.strip():
        st.markdown('<div class="err">Please enter a book title first.</div>',
                    unsafe_allow_html=True)
    else:
        with st.spinner(f'Searching for "{query}"…'):
            results, matched_idx = get_recs(query, df, sim, top_n)

        if results is None:
            st.markdown(f'<div class="err">❌ No match for '
                        f'<strong>"{query}"</strong>. '
                        f'Try a shorter keyword.</div>',
                        unsafe_allow_html=True)
        else:
            # ── MATCHED BOOK HERO ──────────────────────────────
            mb      = df.loc[matched_idx]
            mb_title  = mb.get('title','—')
            mb_author = mb.get('authors','—')
            mb_rating = mb.get('average_rating','—')
            mb_year   = int(mb.get('original_publication_year',0)) \
                        if pd.notna(mb.get('original_publication_year')) else '—'
            mb_url    = mb.get('image_url','') if has_images else ''
            mb_lang   = mb.get('language_code','—')

            cover_lg = cover_img(mb_url, width=110, height=165, fallback_emoji="📚")

            st.markdown(f"""
<div class="matched-hero">
  <div class="matched-cover">{cover_lg}</div>
  <div style="flex:1;">
    <div class="matched-badge">✅ Matched Book</div>
    <div class="matched-title">{mb_title}</div>
    <div class="matched-author">by {mb_author}</div>
    <div class="matched-chips">
      <span class="chip">⭐ {mb_rating}</span>
      <span class="chip">📅 {mb_year}</span>
      <span class="chip">🌐 {mb_lang}</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

            # ── RESULTS GRID ───────────────────────────────────
            st.markdown(
                f'<p class="results-heading">'
                f'Top {len(results)} Similar Books</p>',
                unsafe_allow_html=True)

            # Two-column layout for cards
            left_items  = results.iloc[::2]    # 0,2,4…
            right_items = results.iloc[1::2]   # 1,3,5…

            col_l, col_r = st.columns(2, gap="medium")

            def render_card(row, rank):
                title  = row.get('title','—')
                author = row.get('authors','—')
                rating = row.get('average_rating','—')
                year   = int(row.get('original_publication_year',0)) \
                         if pd.notna(row.get('original_publication_year')) else '—'
                sim_s  = row.get('similarity_score',0)
                url    = row.get('image_url','') if has_images else ''
                bar_w  = int(sim_s * 100)
                img_html = cover_img(url, 72, 108, "📖")

                return f"""
<div class="bcard">
  <div class="bcard-rank">#{rank}</div>
  <div class="bcard-cover">{img_html}</div>
  <div class="bcard-body">
    <div class="bcard-title">{title}</div>
    <div class="bcard-author">by {author}</div>
    <div class="bcard-chips">
      <span class="bcard-chip">⭐ {rating}</span>
      <span class="bcard-chip">📅 {year}</span>
      <span class="bcard-chip">🎯 {sim_s:.0%}</span>
    </div>
    <div class="bcard-bar-label">Match Score</div>
    <div class="bcard-bar-bg">
      <div class="bcard-bar-fill" style="width:{bar_w}%"></div>
    </div>
  </div>
</div>"""

            with col_l:
                for _, row in left_items.iterrows():
                    rank = _ + 1
                    st.markdown(render_card(row, rank),
                                unsafe_allow_html=True)

            with col_r:
                for _, row in right_items.iterrows():
                    rank = _ + 1
                    st.markdown(render_card(row, rank),
                                unsafe_allow_html=True)

            # ── DOWNLOAD ──────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            dl_cols = [c for c in ['title','authors','average_rating',
                                   'original_publication_year',
                                   'similarity_score'] if c in results.columns]
            st.download_button(
                "⬇️  Download results as CSV",
                data=results[dl_cols].to_csv(index=False),
                file_name=f"SmartShelf_{query[:25].replace(' ','_')}.csv",
                mime="text/csv",
            )

# ── EMPTY STATE ────────────────────────────────────────────
else:
    st.markdown("""
<div class="empty-state">
  <div class="empty-icon">📖</div>
  <div class="empty-title">Start with a book you love</div>
  <div class="empty-sub">
    Enter any title above and SmartShelf will find
    the most similar books from our entire library.
  </div>
</div>
""", unsafe_allow_html=True)

# ── FOOTER ─────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;border-top:1px solid #ede8e0;
            padding:24px 0;font-size:0.75rem;color:#b8b0a8;">
  SmartShelf &nbsp;·&nbsp; TF-IDF + Cosine Similarity
  &nbsp;·&nbsp; Goodbooks-10k &nbsp;·&nbsp;
  Built by Naushika Faridi &amp; Siddhant Bhatt
</div>
""", unsafe_allow_html=True)