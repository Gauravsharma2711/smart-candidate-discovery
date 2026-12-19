"""Streamlit interface for Smart Candidate Discovery.

Run from the repository root with python -m streamlit run sandbox/app.py.
The CLI in rank.py has its own query and retrieval depth.
"""

from html import escape
import json
import os
import time

import numpy as np
import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────
# PAGE CONFIG — must be the first Streamlit call
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Smart Candidate Discovery",
    layout="wide",
)

# ─────────────────────────────────────────────
# CONSTANTS — identical to rank.py
# Keeping these in sync ensures the demo matches
# the real ranking step exactly.
# ─────────────────────────────────────────────

MODEL_NAME = "BAAI/bge-base-en-v1.5"

W_SEMANTIC = 0.45
W_CAREER   = 0.35
W_BEHAV    = 0.20

BONUS_PREFERRED_CITY = 0.035
BONUS_INDIA          = 0.015
BONUS_SHORT_NOTICE   = 0.040
BONUS_MEDIUM_NOTICE  = 0.015
BONUS_OPEN_TO_WORK    = 0.015
BONUS_HIGH_DEMAND     = 0.010
BONUS_VERIFIED_SKILLS = 0.010

PENALTY_STALE         = 0.080
PENALTY_SEMI_STALE    = 0.035
PENALTY_LONG_NOTICE   = 0.050
PENALTY_LOW_RESPONSE  = 0.040
PENALTY_NO_INDIA      = 0.020

ARTIFACTS_DIR = "artifacts"

# Both modes reuse the exact same scoring/reasoning logic below —
# only the underlying artifact files and search depth change.
# "test"  -> the 50-candidate sample (fast, for quick checks)
# "full"  -> the full 100,000-candidate dataset (real results)
ARTIFACT_PATHS = {
    "test": {
        "label": "Test sample · 50 profiles",
        "faiss": os.path.join(ARTIFACTS_DIR, "sample_candidates.faiss"),
        "ids":   os.path.join(ARTIFACTS_DIR, "sample_candidate_ids.npy"),
        "meta":  os.path.join(ARTIFACTS_DIR, "sample_metadata.parquet"),
        "search_k": 50,
        "default_top_n": 10,
        "max_top_n": 50,
    },
    "full": {
        "label": "Full dataset · 100,000 profiles",
        "faiss": os.path.join(ARTIFACTS_DIR, "candidates.faiss"),
        "ids":   os.path.join(ARTIFACTS_DIR, "candidate_ids.npy"),
        "meta":  os.path.join(ARTIFACTS_DIR, "candidates_metadata.parquet"),
        "search_k": 300,
        "default_top_n": 20,
        "max_top_n": 100,
    },
}

# Default JD shown when the demo first loads — makes it easy
# for organizers to test with one click instead of typing
SAMPLE_JD = """Senior AI Engineer — Founding Team at Redrob AI.
5-9 years experience. Production embeddings-based retrieval systems
(sentence-transformers, BGE, E5). Vector databases: FAISS, Pinecone,
Weaviate, Qdrant, Milvus, Elasticsearch. Strong Python. Hands-on
experience designing evaluation frameworks for ranking systems
(NDCG, MRR, MAP). Product company experience required — not pure
consulting or IT services backgrounds. Pune/Noida preferred, open
to Hyderabad, Mumbai, Bangalore, Delhi NCR. Sub-30-day notice
period ideal. Active job seeker preferred."""


# ─────────────────────────────────────────────
# CACHED LOADERS
# Streamlit's @st.cache_resource keeps these loaded across
# user interactions — the model and index are only loaded ONCE
# per server session, not on every search.
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model():
    """Loads the embedding model once and keeps it in memory."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device="cpu")


@st.cache_resource(show_spinner=False)
def load_index_and_metadata(mode):
    """
    Loads the FAISS index, candidate ID map, and metadata DataFrame
    for the given mode ("test" or "full").

    Cached per-mode so switching between sample and full dataset in
    the UI doesn't re-load artifacts that are already in memory, and
    doesn't accidentally reuse the other mode's data.
    """
    import faiss

    paths = ARTIFACT_PATHS[mode]
    faiss_file, ids_file, meta_file = paths["faiss"], paths["ids"], paths["meta"]

    if not (os.path.exists(faiss_file) and os.path.exists(ids_file) and os.path.exists(meta_file)):
        return None, None, None, None

    index = faiss.read_index(faiss_file)
    # Search depth scales with dataset size — the sample only has
    # 50 candidates total, the full dataset needs a deeper HNSW search
    # to surface good matches reliably.
    index.hnsw.efSearch = 64 if mode == "test" else 128

    candidate_ids = np.load(ids_file, allow_pickle=True)
    df            = pd.read_parquet(meta_file)

    id_to_row = {cid: i for i, cid in enumerate(candidate_ids)}

    return index, candidate_ids, df, id_to_row


# ─────────────────────────────────────────────
# SCORING — identical formula to rank.py
# ─────────────────────────────────────────────

def compute_composite_score(row):
    """
    Same three-signal composite scoring as rank.py.
    Kept identical so the demo's behaviour matches the real
    ranking step exactly — no surprises at Stage 3 reproduction.
    """
    semantic = float(row.get("semantic_score",   0.0))
    career   = float(row.get("career_score",     0.0)) / 100.0
    behav    = float(row.get("behavioral_score", 0.0)) / 100.0

    composite = (
        (W_SEMANTIC * semantic) +
        (W_CAREER   * career) +
        (W_BEHAV    * behav)
    )

    if row.get("bonus_preferred_city", False):
        composite += BONUS_PREFERRED_CITY
    elif row.get("bonus_india", False):
        composite += BONUS_INDIA

    if row.get("bonus_short_notice", False):
        composite += BONUS_SHORT_NOTICE
    elif row.get("bonus_medium_notice", False):
        composite += BONUS_MEDIUM_NOTICE

    if row.get("open_to_work", False):
        composite += BONUS_OPEN_TO_WORK

    if int(row.get("saved_by_recruiters_30d", 0)) >= 5:
        composite += BONUS_HIGH_DEMAND

    if row.get("has_verified_skills", False):
        composite += BONUS_VERIFIED_SKILLS

    if row.get("penalty_stale", False):
        composite -= PENALTY_STALE
    elif row.get("penalty_semi_stale", False):
        composite -= PENALTY_SEMI_STALE

    if row.get("penalty_long_notice", False):
        composite -= PENALTY_LONG_NOTICE

    if row.get("penalty_low_response", False):
        composite -= PENALTY_LOW_RESPONSE

    if (not bool(row.get("in_india", False)) and
            not bool(row.get("willing_to_relocate", False))):
        composite -= PENALTY_NO_INDIA

    return round(float(np.clip(composite, 0.0, 1.0)), 6)


# ─────────────────────────────────────────────
# REASONING GENERATION — identical to rank.py
# ─────────────────────────────────────────────

def build_reasoning(row, rank):
    """
    Generates the same 2-sentence factual reasoning as rank.py.
    Sentence 1 = qualification facts. Sentence 2 = rank-appropriate
    strength or honest concern.
    """
    rd = json.loads(row.get("reasoning_data", "{}"))

    title          = rd.get("title", row.get("current_title", "Professional"))
    yoe            = rd.get("yoe", row.get("yoe", 0))
    recent_company = rd.get("recent_company", "")
    recent_industry= rd.get("recent_industry", "")
    notice         = int(rd.get("notice_days", 90))
    inactive       = int(rd.get("days_inactive", 0))
    response_rate  = float(rd.get("response_rate", 0))
    github         = float(rd.get("github_score", -1))
    in_city        = bool(rd.get("in_preferred_city", False))
    location       = rd.get("location", "")
    is_product     = bool(row.get("recent_is_product", False))
    product_ratio  = float(rd.get("product_ratio", 0.5))
    n_jobs         = int(rd.get("n_jobs", 1))
    avg_tenure     = float(rd.get("avg_tenure_months", 0))
    oar            = float(rd.get("oar", -1))
    saved          = int(rd.get("saved_by_recruiters", 0))
    endorsements   = int(rd.get("endorsements", 0))

    try:
        ai_signals = json.loads(rd.get("ai_signals", "[]"))
    except Exception:
        ai_signals = []

    try:
        verified_scores = json.loads(rd.get("verified_skill_scores", "{}"))
    except Exception:
        verified_scores = {}

    # ── Sentence 1 ──
    s1_parts = []
    yoe_str = f"{yoe:.0f}" if yoe == int(yoe) else f"{yoe:.1f}"
    s1_parts.append(f"{title} with {yoe_str} years of experience")

    if recent_company and recent_industry:
        if is_product and recent_industry.lower() not in ["it services", "consulting"]:
            s1_parts.append(f"most recently at {recent_company} ({recent_industry})")
        else:
            s1_parts.append(f"at {recent_company}")

    if ai_signals:
        s1_parts.append(f"with demonstrated work in {', '.join(ai_signals[:3])}")

    if verified_scores:
        best_skill = max(verified_scores.items(), key=lambda x: x[1])
        s1_parts.append(f"verified {best_skill[0]} score: {best_skill[1]:.0f}/100")

    sentence1 = "; ".join(s1_parts) + "."
    sentence1 = sentence1[0].upper() + sentence1[1:]

    # ── Sentence 2 ──
    concerns, strengths = [], []

    if inactive > 180:
        concerns.append(f"last active {inactive} days ago")
    elif inactive > 90:
        concerns.append(f"inactive for {inactive} days")
    if notice > 90:
        concerns.append(f"{notice}-day notice period")
    if response_rate < 0.25:
        concerns.append(f"low recruiter response rate ({response_rate:.0%})")
    if oar != -1 and oar < 0.3:
        concerns.append(f"low offer acceptance rate ({oar:.0%})")
    if avg_tenure < 15 and n_jobs > 2:
        concerns.append(f"frequent job changes (avg tenure {avg_tenure:.0f} months)")
    if product_ratio < 0.3:
        concerns.append("limited product-company experience")

    if in_city and location:
        strengths.append(f"based in {location}")
    if notice <= 30:
        strengths.append(f"available within {notice} days")
    if github >= 50:
        strengths.append(f"active GitHub contributor (score: {github:.0f}/100)")
    if saved >= 10:
        strengths.append(f"high market demand — saved by {saved} recruiters recently")
    if endorsements >= 100:
        strengths.append(f"strongly peer-endorsed ({endorsements} endorsements)")
    if response_rate >= 0.7:
        strengths.append(f"highly responsive to recruiters ({response_rate:.0%})")
    if product_ratio >= 0.8:
        strengths.append("strong product-company background")

    if rank <= 10:
        s2 = (f"Strong overall fit — {'; '.join(strengths[:2])}."
              if strengths else
              "Solid alignment with JD on technical depth and availability.")
    elif rank <= 25:
        if concerns and strengths:
            s2 = f"Good candidate overall; note {concerns[0]}, but {strengths[0]} is a positive signal."
        elif strengths:
            s2 = f"Good fit across JD dimensions — {'; '.join(strengths[:2])}."
        else:
            s2 = "Reasonable fit with JD requirements on technical and availability dimensions."
    elif rank <= 60:
        if concerns:
            s2 = (f"Ranked here primarily due to {concerns[0]}; "
                  f"{strengths[0] if strengths else 'technical signals are adequate'}.")
        else:
            s2 = f"Decent technical overlap with JD requirements; {strengths[0] if strengths else 'included on relevant signals'}."
    else:
        if concerns:
            s2 = f"Ranked near threshold — concerns include {'; '.join(concerns[:2])}."
        elif not ai_signals:
            s2 = "No direct AI/ML/retrieval work found in career history; included on adjacent background only."
        else:
            s2 = f"Career shows {ai_signals[0]} but overall JD alignment is limited."

    return f"{sentence1} {s2}"


# ─────────────────────────────────────────────
# CORE SEARCH FUNCTION
# ─────────────────────────────────────────────

def run_search(jd_text, index, candidate_ids, df, id_to_row, mode, top_n=20):
    """
    Embeds the JD, searches the FAISS index, scores every result, and
    returns a ranked DataFrame.

    The dataset mode controls how
    deep the FAISS search goes — the full 100K index needs to pull a
    bigger candidate pool than the 50-candidate sample before scoring
    and filtering down to top_n.
    """
    model = load_model()

    # Build the same condensed, signal-rich query rank.py uses
    jd_query = (
        "Senior AI Engineer with 5-9 years experience at product companies. "
        "Production embeddings-based retrieval systems, vector databases "
        "(FAISS, Pinecone, Weaviate, Qdrant), ranking systems, recommendation "
        "engines, NLP, evaluation frameworks (NDCG, MRR, MAP). Strong Python. "
        "Product company experience required, not consulting. "
        f"{jd_text[:800]}"
    )

    jd_vector = model.encode(
        [jd_query], normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)

    search_k = ARTIFACT_PATHS[mode]["search_k"]
    k = min(search_k, index.ntotal)
    scores, indices = index.search(jd_vector, k)

    rows = []
    for faiss_pos, sem_score in zip(indices[0], scores[0]):
        if faiss_pos < 0:
            continue
        cid      = candidate_ids[faiss_pos]
        meta_idx = id_to_row.get(cid)
        if meta_idx is None:
            continue
        row = df.iloc[meta_idx].to_dict()
        row["semantic_score"] = float(sem_score)
        rows.append(row)

    pool = pd.DataFrame(rows)

    # Filter honeypots, invalid, and disqualified candidates
    pool = pool[pool["is_valid"] == True]
    pool = pool[pool["is_honeypot"] == False]
    pool = pool[pool["is_disqualified"] == False]

    if len(pool) == 0:
        return pool

    pool["composite_score"] = pool.apply(compute_composite_score, axis=1)
    pool = pool.sort_values("composite_score", ascending=False).reset_index(drop=True)
    pool["rank"] = pool.index + 1

    return pool.head(top_n)


# ─────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────

# Presentation only. Streamlit's native widgets keep their keyboard and mobile behavior.
STYLES = """
<style>
.main .block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1100px; padding: 4.5rem 2rem 3rem;
}
[data-testid="stAppViewContainer"] {
    background-image: linear-gradient(135deg, #649a8a0b, #649a8a04);
}
.scd-hero {
    position: relative; isolation: isolate; overflow: hidden;
    background: #103747; color: #fafffd; border-radius: 18px;
    padding: 31px 34px 32px; margin-bottom: 16px;
}
.scd-hero h1 {
    color: inherit; font: inherit; font-size: clamp(1.7rem, 3.5vw, 2.65rem);
    font-weight: 700; letter-spacing: -.045em; line-height: 1.14;
    padding: 0; margin: 14px 0 8px;
}
.scd-brand {
    display: flex; align-items: center; gap: 10px; color: #a2edda;
    font-size: .73rem; letter-spacing: .15em; font-weight: 700;
}
.scd-mark {
    width: 5px; height: 10px; margin: 5px 14px 0 0;
    background: #87dfc7; box-shadow: 7px -3px #ff9c79, 14px -6px #ffd389;
}
.scd-intro {font-size: .98rem; line-height: 1.5; color: #d2e5e9;}
.scd-hero svg {position: absolute; right: 1%; top: 0; height: 100%; width: 33%; z-index: -1;}
[data-testid="stVerticalBlockBorderWrapper"]:has(.stTextArea):has(.stRadio):not(:has(.scd-hero)) {
    border-radius: 16px; padding: 1.35rem 1.55rem;
}
[data-testid="stTextArea"] label p, [data-testid="stRadio"] > label p,
[data-testid="stSlider"] label p {font-size: 1rem; font-weight: 600;}
[data-testid="stTextArea"] textarea {
    font: inherit; font-size: .92rem; line-height: 1.39; padding: 10px 16px;
}
[data-testid="stTextArea"] [data-baseweb="textarea"] {border-radius: 10px;}
[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within {border-color: #15937b;}
.stButton button, .stDownloadButton button {
    border-radius: 9px; min-height: 42px; font-weight: 600;
}
.stButton button[kind="primary"] {
    background: #096957; border-color: #096957; color: white;
}
.stButton button[kind="primary"]:hover {background: #075447; border-color: #075447;}
.stButton button[kind="secondary"]:hover, .stDownloadButton button:hover {
    border-color: #259c83; color: inherit; background: #259c8312;
}
.stButton button:focus-visible, .stDownloadButton button:focus-visible {
    outline: 3px solid #43b19d; outline-offset: 3px;
}
[data-testid="stDecoration"] {background: #197869;}
[data-baseweb="radio"]:has(input:checked) > div:first-child,
[data-testid="stSlider"] [role="slider"] {background: #178574;}
[data-baseweb="slider"] > div:first-child > div:has([role="slider"]) {background: #889c9c55;}
[data-testid="stSlider"] [data-testid="stThumbValue"] {color: inherit; font-weight: 600;}
[data-testid="stSlider"] [role="slider"]:focus-visible {outline: 3px solid #73caba;}
.scd-id {font-size: .87rem; opacity: .78; line-height: 1.55;}
.scd-card {
    border: 1px solid #85979155; padding: 20px 22px;
    border-radius: 13px; font-size: .96rem; line-height: 1.55; overflow-wrap: anywhere;
}
.scd-heading {display: flex; align-items: flex-start; gap: 14px; flex-wrap: wrap;}
.scd-rank {
    background: #d8f4e9; color: #095844; padding: 5px 9px;
    border-radius: 7px; font-size: .88rem; font-weight: 700; font-variant-numeric: tabular-nums;
}
.scd-role {flex: 1 1 200px;}
.scd-role strong {font-size: 1.08rem; line-height: 1.3;}
.scd-score {font-size: .85rem; font-variant-numeric: tabular-nums;}
.scd-score b {font-size: 1.15rem; margin-left: 6px;}
.scd-facts {display: flex; flex-wrap: wrap; gap: 2px 18px; margin-top: 14px; font-size: .91rem; font-weight: 600;}
.scd-reason {margin-top: 6px; opacity: .9;}
@media (max-width: 960px) {
    .scd-hero svg {width: 29%;}
    .scd-hero {padding: 26px;}
    .scd-intro {max-width: 70%;}
}
@media (max-width: 800px) {
    .scd-hero svg {display: none;}
    .scd-intro {max-width: none;}
    .main .block-container, [data-testid="stMainBlockContainer"] {padding: 4rem 1rem 2rem;}
    [data-testid="stVerticalBlockBorderWrapper"]:has(.stTextArea):has(.stRadio):not(:has(.scd-hero)) {padding: 1rem;}
    .scd-hero, .scd-card {padding: 18px;}
    .scd-hero h1 {font-size: 1.55rem; margin: 9px 0 6px;}
    .scd-intro {font-size: .9rem;}
    [data-testid="stTextArea"] textarea {max-height: 152px; font-size: 1rem; line-height: 1.45;}
    .scd-heading {gap: 9px;}
    .scd-role {flex-basis: 65%;}
}
</style>
"""

HEADER = """
<div class="scd-hero">
<div class="scd-brand"><span class="scd-mark"></span>REDROB AI HACKATHON</div>
<h1>Smart Candidate Discovery</h1>
<div class="scd-intro">Search by job description, review ranked profiles and export a shortlist.</div>
<svg viewBox="0 0 340 180" aria-hidden="true" fill="none">
<defs><pattern id="scd-dots" width="17" height="17" patternUnits="userSpaceOnUse">
<circle cx="6" cy="6" r="1.3" fill="#36606c"/></pattern></defs>
<path fill="url(#scd-dots)" d="M0 0h340v180H0z"/>
<g stroke="#5e9a9d" stroke-width="1.3">
<path d="M24 54C91 54 68 91 143 91S210 36 250 36"/>
<path d="M56 136C99 136 82 91 143 91H250"/>
<path d="M104 17C104 70 143 57 143 91S197 146 250 146"/>
</g>
<circle cx="24" cy="54" r="5" fill="#ff9978"/>
<circle cx="56" cy="136" r="5" fill="#92e4cd"/>
<circle cx="104" cy="17" r="5" fill="#ffd080"/>
<circle cx="143" cy="91" r="45" stroke="#498089" stroke-dasharray="3 4"/>
<circle cx="143" cy="91" r="34" fill="#164955" stroke="#94e5ce" stroke-width="2"/>
<circle cx="143" cy="83" r="10" fill="#aceedb"/>
<path d="M125 107q18-25 36 0a24 24 0 0 1-36 0" fill="#aceedb"/>
<g fill="#194554" stroke="#487887">
<rect x="238" y="18" width="86" height="36" rx="8"/>
<rect x="238" y="73" width="86" height="36" rx="8"/>
<rect x="238" y="128" width="86" height="36" rx="8"/>
</g>
<circle cx="255" cy="36" r="8" fill="#92e4cd"/>
<circle cx="255" cy="91" r="8" fill="#ffd080"/>
<circle cx="255" cy="146" r="8" fill="#ff9978"/>
<path d="M273 32h40m-40 8h30m-30 47h36m-36 8h24m-24 47h32m-32 8h19" stroke="#add1d3" stroke-width="3" stroke-linecap="round"/>
</svg>
</div>
"""


def restore_sample():
    st.session_state.jd_text = SAMPLE_JD


def show_shortlist(ranked, elapsed, mode):
    """Render the same rows and explanations that go into the download."""
    export = ranked[["candidate_id", "rank", "composite_score"]].rename(
        columns={"composite_score": "score"}
    )
    export["reasoning"] = [
        build_reasoning(row, int(row["rank"])) for _, row in ranked.iterrows()
    ]

    heading, download = st.columns([3, 1])
    with heading:
        st.subheader("Shortlist")
        st.caption(f"{len(ranked)} candidates · {elapsed:.2f} seconds · Scores are for comparison only.")
    with download:
        st.download_button(
            "Download CSV",
            data=export.to_csv(index=False),
            file_name=f"smart_candidate_discovery_results_{mode}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    for (_, row), reason in zip(ranked.iterrows(), export["reasoning"]):
        role = escape(str(row.get("current_title") or "Untitled role"))
        identity = " · ".join(
            str(value) for value in (row.get("current_company"), row["candidate_id"]) if value
        )
        facts = "".join(f"<span>{escape(fact)}</span>" for fact in filter(None, [
            str(row.get("location") or ""),
            f"{row.get('yoe', 0):g} years of experience",
            f"{int(row.get('notice_period_days', 0))}-day notice",
        ]))
        st.html(
            f'<article class="scd-card"><div class="scd-heading">'
            f'<span class="scd-rank">#{int(row["rank"])}</span>'
            f'<div class="scd-role"><strong>{role}</strong>'
            f'<div class="scd-id">{escape(identity)}</div></div>'
            f'<div class="scd-score">Score <b>{row["composite_score"]:.3f}</b></div>'
            f'</div><div class="scd-facts">{facts}</div>'
            f'<div class="scd-reason">{escape(reason)}</div></article>'
        )


def main():
    st.markdown(STYLES, unsafe_allow_html=True)
    st.markdown(HEADER, unsafe_allow_html=True)
    st.session_state.setdefault("jd_text", SAMPLE_JD)

    with st.container(border=True):
        editor, settings = st.columns([2.1, 1], gap="medium")
        with editor:

            jd_text = st.text_area(
                "Job description", key="jd_text", height=210,
                placeholder="Enter the role, required skills and experience…",
            )
            st.button("Restore sample", on_click=restore_sample)

        with settings:
            mode = st.radio(
                "Dataset", options=["test", "full"], key="mode",
                format_func=lambda key: ARTIFACT_PATHS[key]["label"],
            )
            cfg = ARTIFACT_PATHS[mode]
            top_n = st.slider(
                "Candidates to show", min_value=5, max_value=cfg["max_top_n"],
                value=cfg["default_top_n"], step=5, key=f"limit_{mode}",
            )
            st.caption(
                f"Up to {cfg['search_k']} profiles are checked for eligibility after retrieval."
            )
            run_button = st.button("Find candidates", type="primary", use_container_width=True)

    # Store only this session's shortlist. A download reruns the script, but
    # edits to any search input must invalidate both the list and its CSV.
    query = (mode, top_n, jd_text)
    previous = st.session_state.get("shortlist")
    if run_button or (previous is not None and previous[0] != query):
        st.session_state.pop("shortlist", None)

    if run_button:
        if not jd_text.strip():
            st.warning("Enter a job description or restore the sample before searching.")
            return

        with st.spinner("Searching profiles and checking eligibility…"):
            start = time.perf_counter()
            try:
                index, candidate_ids, df, id_to_row = load_index_and_metadata(mode)
            except (OSError, RuntimeError, ValueError):
                st.error("Could not read the dataset. Check that Git LFS downloaded all three files.")
                return
            if index is None:
                st.error(
                    "This dataset is unavailable. Switch datasets or restore the following files "
                    f"with Git LFS.\n\n- `{cfg['faiss']}`\n- `{cfg['ids']}`\n- `{cfg['meta']}`"
                )
                return
            try:
                ranked = run_search(jd_text, index, candidate_ids, df, id_to_row, mode, top_n=top_n)
            except (OSError, RuntimeError):
                st.error("Search is unavailable. Check the model download and try again.")
                return
            if ranked.empty:
                st.info("No eligible profiles found. Try a broader description or a different dataset.")
                return
            st.session_state.shortlist = (query, ranked.copy(), time.perf_counter() - start)

    if "shortlist" in st.session_state:
        _, ranked, elapsed = st.session_state.shortlist
        show_shortlist(ranked, elapsed, mode)

    with st.expander("How ranking works"):
        st.write(
            "The search combines the Senior AI Engineer brief with the first 800 characters "
            "of your description. It retrieves nearby profiles, checks eligibility and "
            "weighs the search value (45%), experience (35%) and activity (20%). "
            "Location, availability and notice period also affect the score."
        )
        st.caption(
            "The current formula gives higher scores to larger search distances. "
            "Review the evidence for each profile before using the ranking."
        )


if __name__ == "__main__":
    main()
