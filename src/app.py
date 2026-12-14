import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import joblib
import re
import html
import math
import random
import os
import json
import base64
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.neighbors import NearestNeighbors
from difflib import get_close_matches

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def asset_path(*parts: str) -> str:
    return os.path.join(BASE_DIR, *parts)


st.set_page_config(
    page_title="Content-Based Movie Recommendation",
    layout="wide",
)

# ==============================
# Helpers
# ==============================
def remove_year_from_title(title: str) -> str:
    return re.sub(r"\(\d{4}\)", "", str(title)).strip()

def to_norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())

# ==============================
# Load data & load model
# ==============================
@st.cache_resource(show_spinner=True)
def load_data_and_model():
    movies = pd.read_csv(asset_path("movies.csv"))
    ratings = pd.read_csv(asset_path("ratings.csv"))

    df = pd.merge(movies, ratings, on="movieId")
    # buang kolom tidak dipakai, TAPI simpan movieId
    df = df.drop(columns=["timestamp", "userId", "rating"], errors="ignore")

    # Satu baris per film biar konsisten
    df.drop_duplicates(subset=["movieId"], inplace=True)

    # Preprocessing sama seperti training
    df["title"] = df["title"].apply(remove_year_from_title)
    df["genre"] = df["genres"].apply(lambda x: str(x).split("|"))
    df = df.drop(columns=["genres"], errors="ignore")
    df["title_norm"] = df["title"].apply(to_norm)

    idx_map = pd.read_csv(asset_path("titles_index.csv"))  # cols: training_index, movieId, title
    idx_map = idx_map.drop_duplicates(subset=["movieId"]).sort_values("training_index")

    # re-order df agar PERSIS seperti saat training
    df = idx_map[["movieId"]].merge(df, on="movieId", how="left", sort=False)

    genre_docs = df["genre"].apply(lambda xs: " ".join(xs))
    try:
        tfidf_title: TfidfVectorizer = joblib.load(asset_path("tfidf_title.pkl"))
        tfidf_genre: TfidfVectorizer = joblib.load(asset_path("tfidf_genre.pkl"))
        nn: NearestNeighbors = joblib.load(asset_path("nn_model.pkl"))
        X_title = tfidf_title.transform(df["title"])
        X_genre = tfidf_genre.transform(genre_docs)
        X = hstack([X_title, X_genre]).tocsr()
    except Exception:
        tfidf_title = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        tfidf_genre = TfidfVectorizer(token_pattern=r"[^ ]+")
        X_title = tfidf_title.fit_transform(df["title"])
        X_genre = tfidf_genre.fit_transform(genre_docs)
        X = hstack([X_title, X_genre]).tocsr()
        nn = NearestNeighbors(metric="cosine", algorithm="brute")
        nn.fit(X)

    # sanity check
    try:
        n_fit = getattr(nn, "_fit_X", None).shape[0]
        if n_fit != X.shape[0]:
            st.error(
                f"Model/data mismatch: model rows={n_fit}, current rows={X.shape[0]}. "
                "Pastikan titles_index.csv dibuat dari df yang sama saat fit."
            )
    except Exception:
        pass

    # mapping judul_norm -> index
    norm_to_index = {t: i for i, t in enumerate(df["title_norm"].values)}

    return df, X, nn, norm_to_index

df, X, nn, norm_to_index = load_data_and_model()


def recommend_movies(movie_title: str, num_recommendations: int = 5):
    query_norm = to_norm(movie_title)

    if query_norm not in norm_to_index:
        # saran judul mirip
        candidates = list(norm_to_index.keys())
        suggestions = get_close_matches(query_norm, candidates, n=5, cutoff=0.6)
        return [], (
            "Film tidak ditemukan. Mungkin maksud Anda: "
            + ", ".join([df["title"].iloc[norm_to_index[s]] for s in suggestions])
            if suggestions else "Film tidak ditemukan dalam dataset."
        )

    idx = norm_to_index[query_norm]
    k = min(num_recommendations + 50, X.shape[0])
    distances, indices = nn.kneighbors(X[idx], n_neighbors=k)

    recs, seen_idx, seen_titles = [], {idx}, {df["title"].iloc[idx]}
    for dist, i in zip(distances[0], indices[0]):
        title_i = df["title"].iloc[i]
        # dedup: skip diri sendiri & judul yang sama
        if i in seen_idx or title_i in seen_titles:
            continue
        similarity = 1.0 - float(dist)  # cosine similarity
        recs.append((title_i, similarity))
        seen_idx.add(i)
        seen_titles.add(title_i)
        if len(recs) >= num_recommendations:
            break

    if not recs:
        return [], "Tidak ada rekomendasi yang ditemukan."
    return recs, ""


# ==============================
# Metadata tambahan khusus tampilan & analitik (tidak mengubah model)
# ==============================
@st.cache_data(show_spinner=False)
def load_catalog_metadata():
    movies_raw = pd.read_csv(asset_path("movies.csv"))
    ratings_raw = pd.read_csv(asset_path("ratings.csv"))

    rating_stats = (
        ratings_raw.groupby("movieId")["rating"]
        .agg(avg_rating="mean", rating_count="count")
        .reset_index()
    )

    meta = movies_raw.merge(rating_stats, on="movieId", how="inner")
    meta["year"] = pd.to_numeric(meta["title"].str.extract(r"\((\d{4})\)")[0], errors="coerce").astype("Int64")
    meta["clean_title"] = meta["title"].apply(remove_year_from_title)
    meta["genre_list"] = meta["genres"].apply(
        lambda x: [g for g in str(x).split("|") if g and g != "(no genres listed)"]
    )
    meta["genre_str"] = meta["genre_list"].apply(lambda gs: ", ".join(gs) if gs else "Tanpa genre")
    meta["avg_rating"] = meta["avg_rating"].round(2)

    title_meta = (
        meta.sort_values("rating_count", ascending=False)
        .drop_duplicates(subset=["clean_title"])
        .set_index("clean_title")[["year", "genre_list", "genre_str", "avg_rating", "rating_count"]]
        .to_dict(orient="index")
    )

    rating_dist = ratings_raw["rating"].value_counts().sort_index()
    return meta, title_meta, rating_dist, len(ratings_raw), ratings_raw["rating"].mean()


catalog_df, title_meta, rating_dist, total_ratings, overall_avg_rating = load_catalog_metadata()
all_unique_titles = sorted(df["title"].unique())
all_unique_genres = sorted({g for gs in catalog_df["genre_list"] for g in gs})

FEATURED_POSTERS = [
    ("Inception", "Inception", "posters/inception.jpg"),
    ("Interstellar", "Interstellar", "posters/interstellar.jpg"),
    ("Matrix, The", "The Matrix", "posters/matrix.jpg"),
    ("Dark Knight, The", "The Dark Knight", "posters/dark_knight.jpg"),
    ("Jurassic Park", "Jurassic Park", "posters/jurassic_park.jpg"),
    ("Blade Runner", "Blade Runner", "posters/blade_runner.jpg"),
    ("Paranormal Activity", "Paranormal Activity", "posters/paranormal_activity.jpg"),
]


@st.cache_data(show_spinner=False)
def load_featured_gallery_items():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    items = []
    for dataset_title, display_title, rel_path in FEATURED_POSTERS:
        if to_norm(dataset_title) not in norm_to_index:
            continue
        full_path = os.path.join(base_dir, rel_path)
        if not os.path.exists(full_path):
            continue
        with open(full_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        info = title_meta.get(dataset_title, {})
        year_val = info.get("year")
        year_str = str(int(year_val)) if pd.notna(year_val) else "-"
        genres = info.get("genre_list", [])
        genre_short = " / ".join(genres[:3]) if genres else "Tanpa genre"
        avg_r = info.get("avg_rating")
        cnt_r = info.get("rating_count")
        rating_str = f"{avg_r:.2f}" if avg_r is not None else "-"
        count_str = f"{int(cnt_r):,} ulasan" if cnt_r is not None else "-"
        items.append(
            {
                "dataset_title": dataset_title,
                "display_title": display_title,
                "year": year_str,
                "genres": genre_short,
                "rating": rating_str,
                "count": count_str,
                "img": f"data:image/jpeg;base64,{b64}",
            }
        )
    return items


featured_gallery_items = load_featured_gallery_items()


@st.cache_data(show_spinner=False)
def load_background_data_uri() -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bg_path = os.path.join(base_dir, "posters", "cinema_bg.jpg")
    if not os.path.exists(bg_path):
        return ""
    with open(bg_path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("ascii")


bg_data_uri = load_background_data_uri()


def render_coverflow_gallery(items: list, height: int = 395):
    if not items:
        return
    data_json = json.dumps(items)
    gallery_html = f"""
    <!DOCTYPE html>
    <html lang="id">
    <head>
    <meta charset="utf-8" />
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            user-select: none;
            -webkit-user-select: none;
        }}
        html, body {{
            width: 100%;
            height: 100%;
            background: transparent;
            color: #EAE6DF;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            overflow: hidden;
        }}
        .cf-shell {{
            width: 100%;
            background-color: rgba(20, 20, 20, 0.78);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid rgba(197, 160, 89, 0.16);
            border-radius: 10px;
            padding: 14px 20px 14px 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
        }}
        .cf-stage-wrap {{
            position: relative;
            width: 100%;
            height: 292px;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            cursor: default;
        }}
        .cf-stage {{
            position: relative;
            width: 100%;
            height: 100%;
            pointer-events: none;
        }}
        .cf-card {{
            position: absolute;
            top: 50%;
            left: 50%;
            width: 186px;
            height: 270px;
            margin-top: -135px;
            margin-left: -93px;
            border-radius: 8px;
            overflow: visible;
            background: transparent;
            transition: transform 0.58s cubic-bezier(0.22, 1, 0.36, 1),
                        opacity 0.45s ease,
                        filter 0.45s ease;
            will-change: transform, opacity;
            cursor: pointer;
            pointer-events: auto;
        }}
        .cf-card * {{
            pointer-events: none;
        }}
        .cf-card-inner {{
            position: relative;
            width: 100%;
            height: 100%;
            border-radius: 8px;
            overflow: hidden;
            background-color: #1A1A1A;
            border: 1px solid #2F2F2F;
            box-shadow: 0 16px 36px rgba(0, 0, 0, 0.65);
            transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.35s ease,
                        box-shadow 0.45s ease;
            will-change: transform;
        }}
        .cf-card:not(.is-active):hover {{
            filter: brightness(0.95) !important;
        }}
        .cf-card:not(.is-active):hover .cf-card-inner {{
            border-color: rgba(197, 160, 89, 0.6);
            box-shadow: 0 20px 42px rgba(0, 0, 0, 0.78);
        }}
        .cf-card.is-active {{
            cursor: default;
        }}
        .cf-card.is-active .cf-card-inner {{
            border-color: rgba(197, 160, 89, 0.68);
            box-shadow: 0 24px 52px rgba(0, 0, 0, 0.82), 0 0 0 1px rgba(197, 160, 89, 0.22);
        }}

        /* Slow cinematic Ken Burns zoom pada poster aktif */
        @keyframes kenBurns {{
            0% {{ transform: scale(1.0); }}
            100% {{ transform: scale(1.06); }}
        }}
        .cf-card img {{
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            transform: scale(1.0);
            transition: transform 0.8s ease;
        }}
        .cf-card.is-active img {{
            animation: kenBurns 11s ease-in-out infinite alternate;
        }}

        /* Sapuan kilau cahaya tipis seperti poster di balik kaca bioskop */
        .cf-sheen {{
            position: absolute;
            top: 0;
            left: -130%;
            width: 75%;
            height: 100%;
            background: linear-gradient(
                115deg,
                rgba(255, 248, 232, 0) 0%,
                rgba(255, 245, 222, 0.14) 50%,
                rgba(255, 248, 232, 0) 100%
            );
            transform: skewX(-18deg);
            pointer-events: none;
        }}
        @keyframes sheenSweep {{
            0% {{ left: -130%; opacity: 0; }}
            18% {{ opacity: 1; }}
            100% {{ left: 155%; opacity: 0; }}
        }}
        .cf-card:not(.is-active):hover .cf-sheen,
        .cf-card.sheen-play .cf-sheen {{
            animation: sheenSweep 0.85s cubic-bezier(0.22, 1, 0.36, 1) forwards;
        }}

        /* Pantulan cahaya lembut mengikuti kursor pada poster aktif */
        .cf-glare {{
            position: absolute;
            inset: 0;
            opacity: 0;
            transition: opacity 0.28s ease;
            pointer-events: none;
        }}
        .cf-card.is-active.is-tilting .cf-glare {{
            opacity: 1;
        }}

        .cf-vignette {{
            position: absolute;
            inset: 0;
            background: linear-gradient(
                to top,
                rgba(10, 10, 10, 0.94) 0%,
                rgba(10, 10, 10, 0.46) 34%,
                rgba(10, 10, 10, 0.04) 68%,
                rgba(10, 10, 10, 0.12) 100%
            );
            pointer-events: none;
        }}
        .cf-card-caption {{
            position: absolute;
            left: 0;
            right: 0;
            bottom: 0;
            padding: 13px 13px 12px 13px;
            pointer-events: none;
            transition: transform 0.45s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.4s ease;
        }}
        .cf-card:not(.is-active) .cf-card-caption {{
            opacity: 0.78;
            transform: translateY(3px);
        }}
        .cf-card.is-active .cf-card-caption {{
            opacity: 1;
            transform: translateY(0);
        }}
        .cf-card-year {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 11px;
            letter-spacing: 0.1em;
            color: #C5A059;
            margin-bottom: 3px;
        }}
        .cf-card-title {{
            font-family: Georgia, "Times New Roman", serif;
            font-size: 15px;
            color: #F7F4EE;
            line-height: 1.24;
        }}

        /* Transisi fade-up halus untuk teks info aktif */
        @keyframes captionFadeUp {{
            from {{
                opacity: 0;
                transform: translateY(6px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}
        .cf-active-info.animate-in {{
            animation: captionFadeUp 0.42s cubic-bezier(0.22, 1, 0.36, 1) forwards;
        }}

        .cf-footer {{
            width: 100%;
            margin-top: 8px;
            padding-top: 10px;
            border-top: 1px solid #232323;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
        }}
        .cf-active-info {{
            font-size: 13px;
            color: #B5AFA5;
            line-height: 1.4;
        }}
        .cf-active-info strong {{
            font-family: Georgia, "Times New Roman", serif;
            font-size: 15px;
            font-weight: 400;
            color: #F5F2EB;
            margin-right: 8px;
        }}
        .cf-active-info .mono {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            color: #C5A059;
        }}
        .cf-right-meta {{
            display: flex;
            align-items: center;
            gap: 14px;
        }}
        .cf-hint {{
            font-size: 11.5px;
            color: #7E7870;
            letter-spacing: 0.02em;
        }}
        .cf-dots {{
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        .cf-dot {{
            width: 16px;
            height: 3px;
            border-radius: 2px;
            background: #2E2E2E;
            border: none;
            cursor: pointer;
            padding: 0;
            transition: background-color 0.25s ease, width 0.25s ease;
        }}
        .cf-dot:hover {{
            background: #6B5B3B;
        }}
        .cf-dot.is-active {{
            width: 30px;
            background: #C5A059;
        }}
    </style>
    </head>
    <body>
    <div class="cf-shell" tabindex="0" id="cfShell">
        <div class="cf-stage-wrap" id="cfStageWrap">
            <div class="cf-stage" id="cfStage"></div>
        </div>

        <div class="cf-footer">
            <div class="cf-active-info" id="cfActiveInfo"></div>
            <div class="cf-right-meta">
                <span class="cf-hint">Klik poster samping untuk memajukan</span>
                <div class="cf-dots" id="cfDots"></div>
            </div>
        </div>
    </div>

    <script>
        const items = {data_json};
        const total = items.length;
        let currentPos = 0;

        const stage = document.getElementById("cfStage");
        const dotsWrap = document.getElementById("cfDots");
        const infoEl = document.getElementById("cfActiveInfo");
        const shell = document.getElementById("cfShell");

        function modIndex(n) {{
            return ((Math.round(n) % total) + total) % total;
        }}

        function circularOffset(index, pos) {{
            let diff = ((index - pos) % total + total) % total;
            if (diff > total / 2) diff -= total;
            return diff;
        }}

        let lastActiveIdx = -1;

        const cards = items.map((item, idx) => {{
            const card = document.createElement("div");
            card.className = "cf-card";
            card.innerHTML =
                `<div class="cf-card-inner">` +
                    `<img src="${{item.img}}" alt="${{item.display_title}}" draggable="false" />` +
                    `<div class="cf-vignette"></div>` +
                    `<div class="cf-glare"></div>` +
                    `<div class="cf-sheen"></div>` +
                    `<div class="cf-card-caption">` +
                        `<div class="cf-card-year">${{item.year}}</div>` +
                        `<div class="cf-card-title">${{item.display_title}}</div>` +
                    `</div>` +
                `</div>`;

            const inner = card.querySelector(".cf-card-inner");
            const glare = card.querySelector(".cf-glare");

            card.addEventListener("click", () => {{
                const diff = circularOffset(idx, currentPos);
                if (Math.abs(diff) > 0.01) {{
                    currentPos = Math.round(currentPos + diff);
                    render();
                }}
            }});

            // Tilt 3D halus + pantulan cahaya lembut mengikuti kursor pada poster depan
            card.addEventListener("mousemove", (e) => {{
                if (!card.classList.contains("is-active")) return;
                const rect = card.getBoundingClientRect();
                const px = (e.clientX - rect.left) / rect.width;
                const py = (e.clientY - rect.top) / rect.height;
                const rotY = (px - 0.5) * 10;
                const rotX = (0.5 - py) * 8;
                card.classList.add("is-tilting");
                inner.style.transform = `perspective(700px) rotateX(${{rotX.toFixed(2)}}deg) rotateY(${{rotY.toFixed(2)}}deg)`;
                glare.style.background = `radial-gradient(circle at ${{(px * 100).toFixed(1)}}% ${{(py * 100).toFixed(1)}}%, rgba(245, 232, 200, 0.16) 0%, rgba(245, 232, 200, 0) 62%)`;
            }});

            card.addEventListener("mouseleave", () => {{
                card.classList.remove("is-tilting");
                inner.style.transform = "perspective(700px) rotateX(0deg) rotateY(0deg)";
            }});

            stage.appendChild(card);
            return card;
        }});

        const dots = items.map((item, idx) => {{
            const dot = document.createElement("button");
            dot.className = "cf-dot";
            dot.setAttribute("aria-label", item.display_title);
            dot.addEventListener("click", () => {{
                const diff = circularOffset(idx, currentPos);
                currentPos = Math.round(currentPos + diff);
                render();
            }});
            dotsWrap.appendChild(dot);
            return dot;
        }});

        function render() {{
            const activeIdx = modIndex(currentPos);
            const changed = activeIdx !== lastActiveIdx;

            cards.forEach((card, idx) => {{
                const offset = circularOffset(idx, currentPos);
                const absOff = Math.abs(offset);
                const sign = offset >= 0 ? 1 : -1;
                const isNowActive = absOff < 0.35;
                card.classList.toggle("is-active", isNowActive);

                if (!isNowActive) {{
                    card.classList.remove("is-tilting", "sheen-play");
                    const inner = card.querySelector(".cf-card-inner");
                    if (inner) inner.style.transform = "perspective(700px) rotateX(0deg) rotateY(0deg)";
                }} else if (changed && lastActiveIdx !== -1) {{
                    card.classList.remove("sheen-play");
                    void card.offsetWidth;
                    card.classList.add("sheen-play");
                }}

                if (absOff <= 2.65) {{
                    const tx = sign * (absOff <= 1 ? absOff * 162 : 162 + (absOff - 1) * 124);
                    const sc = Math.max(0.56, 1 - absOff * 0.16);
                    const ry = -sign * Math.min(34, absOff * 20);
                    const op = absOff <= 1 ? (1 - absOff * 0.22) : Math.max(0, 0.78 - (absOff - 1) * 0.42);
                    const br = Math.max(0.42, 1 - absOff * 0.26);
                    const zi = Math.round(50 - absOff * 15);

                    card.style.transform = `perspective(1000px) translateX(${{tx.toFixed(1)}}px) scale(${{sc.toFixed(3)}}) rotateY(${{ry.toFixed(1)}}deg)`;
                    card.style.opacity = op.toFixed(3);
                    card.style.filter = `brightness(${{br.toFixed(2)}})`;
                    card.style.zIndex = String(zi);
                    card.style.pointerEvents = "auto";
                }} else {{
                    const tx = sign * 360;
                    card.style.transform = `perspective(1000px) translateX(${{tx}}px) scale(0.52) rotateY(${{-sign * 36}}deg)`;
                    card.style.opacity = "0";
                    card.style.filter = "brightness(0.32)";
                    card.style.zIndex = "1";
                    card.style.pointerEvents = "none";
                }}
            }});

            dots.forEach((dot, idx) => {{
                dot.classList.toggle("is-active", idx === activeIdx);
            }});

            const activeItem = items[activeIdx];
            infoEl.innerHTML =
                `<strong>${{activeItem.display_title}}</strong>` +
                `${{activeItem.year}} &middot; ${{activeItem.genres}} &middot; ` +
                `Rating <span class="mono">${{activeItem.rating}}</span> (${{activeItem.count}})`;

            if (changed) {{
                infoEl.classList.remove("animate-in");
                void infoEl.offsetWidth;
                infoEl.classList.add("animate-in");
                lastActiveIdx = activeIdx;
            }}
        }}

        shell.addEventListener("keydown", (e) => {{
            if (e.key === "ArrowLeft") {{
                currentPos = Math.round(currentPos) - 1;
                render();
            }}
            if (e.key === "ArrowRight") {{
                currentPos = Math.round(currentPos) + 1;
                render();
            }}
        }});

        render();
    </script>
    </body>
    </html>
    """
    components.html(gallery_html, height=height, scrolling=False)

if "selected_movie" not in st.session_state:
    st.session_state["selected_movie"] = ""
if "search_history" not in st.session_state:
    st.session_state["search_history"] = []
if "catalog_page" not in st.session_state:
    st.session_state["catalog_page"] = 1
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "Rekomendasi Film"
if "selected_genres" not in st.session_state:
    st.session_state["selected_genres"] = []
if "scroll_to_search" not in st.session_state:
    st.session_state["scroll_to_search"] = False
if "scroll_nonce" not in st.session_state:
    st.session_state["scroll_nonce"] = 0


def trigger_scroll_to_search():
    st.session_state["scroll_to_search"] = True
    st.session_state["scroll_nonce"] += 1


def go_to_recommendations():
    st.session_state["active_tab"] = "Rekomendasi Film"
    st.session_state["movie_text_input"] = st.session_state.get("selected_movie", "")
    trigger_scroll_to_search()


def set_movie_query(title: str):
    st.session_state["selected_movie"] = title
    st.session_state["movie_text_input"] = title
    st.session_state["active_tab"] = "Rekomendasi Film"
    trigger_scroll_to_search()


def pick_random_movie():
    set_movie_query(random.choice(all_unique_titles))


def on_genre_pick():
    picked = st.session_state.get("genre_picker", "")
    if picked and picked not in st.session_state["selected_genres"]:
        st.session_state["selected_genres"].append(picked)
        st.session_state["catalog_page"] = 1
    st.session_state["genre_picker"] = ""


def remove_genre(genre_name: str):
    if genre_name in st.session_state["selected_genres"]:
        st.session_state["selected_genres"].remove(genre_name)
        st.session_state["catalog_page"] = 1


def clear_genres():
    st.session_state["selected_genres"] = []
    st.session_state["catalog_page"] = 1


def clean_html(raw: str) -> str:
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def render_interactive_catalog_table(frame: pd.DataFrame, total_all: int):
    rows_data = [
        [
            str(row["clean_title"]),
            str(int(row["year"])) if pd.notna(row["year"]) else "-",
            str(row["genre_str"]),
            f"{row['avg_rating']:.2f}" if pd.notna(row["avg_rating"]) else "-",
            int(row["rating_count"]) if pd.notna(row["rating_count"]) else 0,
        ]
        for _, row in frame.iterrows()
    ]
    data_json = json.dumps(rows_data, separators=(",", ":")).replace("</", "<\\/")
    table_html = f"""
    <!DOCTYPE html>
    <html lang="id">
    <head>
    <meta charset="utf-8" />
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        html, body {{
            width: 100%;
            background: transparent;
            color: #EAE6DF;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            overflow: hidden;
        }}
        .cat-shell {{
            width: 100%;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }}
        .cat-bar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            padding: 2px 2px;
        }}
        .cat-info {{
            font-size: 13px;
            color: #9A948A;
        }}
        .cat-info strong {{
            color: #EAE6DF;
            font-weight: 500;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }}
        .cat-controls {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .cat-btn {{
            background-color: rgba(24, 24, 25, 0.9);
            color: #EAE6DF;
            border: 1px solid #2F2F2F;
            border-radius: 6px;
            padding: 7px 14px;
            font-size: 13px;
            cursor: pointer;
            transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.18s ease,
                        background-color 0.18s ease,
                        color 0.18s ease;
        }}
        .cat-btn:hover:not(:disabled) {{
            background-color: #23201B;
            border-color: #C5A059;
            color: #F7F4EE;
            transform: translateY(-1px);
        }}
        .cat-btn:active:not(:disabled) {{
            transform: translateY(0);
        }}
        .cat-btn:disabled {{
            opacity: 0.38;
            cursor: not-allowed;
        }}
        .cat-page-pill {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 12.5px;
            color: #C5A059;
            background-color: rgba(22, 22, 23, 0.86);
            border: 1px solid #2A2A2A;
            border-radius: 6px;
            padding: 6px 12px;
            min-width: 96px;
            text-align: center;
        }}
        .cat-size {{
            background-color: rgba(24, 24, 25, 0.9);
            color: #D8D2C7;
            border: 1px solid #2F2F2F;
            border-radius: 6px;
            padding: 6px 10px;
            font-size: 12.5px;
            cursor: pointer;
            outline: none;
            transition: border-color 0.18s ease;
        }}
        .cat-size:hover, .cat-size:focus {{
            border-color: #C5A059;
        }}
        .table-wrap {{
            width: 100%;
            height: 525px;
            overflow-y: auto;
            overflow-x: auto;
            border: 1px solid #262626;
            border-radius: 8px;
            background-color: rgba(20, 20, 21, 0.86);
        }}
        .table-wrap::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        .table-wrap::-webkit-scrollbar-track {{
            background: #141415;
        }}
        .table-wrap::-webkit-scrollbar-thumb {{
            background: #2E2D2A;
            border-radius: 4px;
        }}
        .table-wrap::-webkit-scrollbar-thumb:hover {{
            background: #524732;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        }}
        thead th {{
            position: sticky;
            top: 0;
            z-index: 2;
            background-color: #1B1B1C;
            color: #9A948A;
            font-size: 11.5px;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            text-align: left;
            padding: 14px 16px;
            border-bottom: 1px solid #2C2C2C;
        }}
        tbody {{
            transition: opacity 0.16s ease;
        }}
        tbody.is-swapping {{
            opacity: 0.35;
        }}
        tbody td {{
            padding: 13px 16px;
            border-bottom: 1px solid #222222;
            color: #EAE6DF;
            vertical-align: middle;
            line-height: 1.45;
        }}
        tbody tr {{
            transition: background-color 0.16s ease;
        }}
        tbody tr:last-child td {{
            border-bottom: none;
        }}
        tbody tr:hover {{
            background-color: #211F1B;
        }}
        .col-center {{
            text-align: center !important;
        }}
        .col-mono {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 13.5px;
        }}
        .col-muted {{
            color: #847E75;
        }}
        .col-accent {{
            color: #C5A059;
            font-weight: 500;
        }}
        .col-title {{
            font-weight: 500;
            color: #F4F1EB;
        }}
        .col-genre {{
            color: #9D978D;
            font-size: 13px;
        }}
    </style>
    </head>
    <body>
    <div class="cat-shell">
        <div class="cat-bar">
            <div class="cat-info" id="catInfoTop"></div>
            <div class="cat-controls">
                <select class="cat-size" id="pageSizeSel" aria-label="Baris per halaman">
                    <option value="25" selected>25 / halaman</option>
                    <option value="50">50 / halaman</option>
                    <option value="100">100 / halaman</option>
                </select>
                <button class="cat-btn" id="btnPrevTop">Halaman sebelumnya</button>
                <span class="cat-page-pill" id="pagePillTop">1 / 1</span>
                <button class="cat-btn" id="btnNextTop">Halaman berikutnya</button>
            </div>
        </div>

        <div class="table-wrap" id="tableWrap">
            <table>
                <thead>
                    <tr>
                        <th class="col-center" style="width: 66px;">No</th>
                        <th>Judul</th>
                        <th class="col-center" style="width: 96px;">Tahun</th>
                        <th>Genre</th>
                        <th class="col-center" style="width: 96px;">Rating</th>
                        <th class="col-center" style="width: 108px;">Ulasan</th>
                    </tr>
                </thead>
                <tbody id="tableBody"></tbody>
            </table>
        </div>

        <div class="cat-bar">
            <div class="cat-info" id="catInfoBot"></div>
            <div class="cat-controls">
                <button class="cat-btn" id="btnPrevBot">Halaman sebelumnya</button>
                <span class="cat-page-pill" id="pagePillBot">1 / 1</span>
                <button class="cat-btn" id="btnNextBot">Halaman berikutnya</button>
            </div>
        </div>
    </div>

    <script>
        const rows = {data_json};
        const totalAll = {int(total_all)};
        let page = 1;
        let pageSize = 25;

        const tbody = document.getElementById("tableBody");
        const tableWrap = document.getElementById("tableWrap");
        const infoTop = document.getElementById("catInfoTop");
        const infoBot = document.getElementById("catInfoBot");
        const pillTop = document.getElementById("pagePillTop");
        const pillBot = document.getElementById("pagePillBot");
        const btnPrevTop = document.getElementById("btnPrevTop");
        const btnNextTop = document.getElementById("btnNextTop");
        const btnPrevBot = document.getElementById("btnPrevBot");
        const btnNextBot = document.getElementById("btnNextBot");
        const sizeSel = document.getElementById("pageSizeSel");

        function esc(s) {{
            return String(s)
                .replace(/&/g, "&amp;")
                .replace(/</g, "&lt;")
                .replace(/>/g, "&gt;")
                .replace(/"/g, "&quot;");
        }}

        function fmtNum(n) {{
            return Number(n).toLocaleString("en-US");
        }}

        function renderPage(animate) {{
            const total = rows.length;
            const totalPages = Math.max(1, Math.ceil(total / pageSize));
            if (page > totalPages) page = totalPages;
            if (page < 1) page = 1;

            const start = (page - 1) * pageSize;
            const end = Math.min(start + pageSize, total);
            const slice = rows.slice(start, end);

            const draw = () => {{
                let htmlStr = "";
                for (let i = 0; i < slice.length; i++) {{
                    const r = slice[i];
                    const no = String(start + i + 1).padStart(2, "0");
                    htmlStr +=
                        `<tr>` +
                            `<td class="col-center col-mono col-muted">${{no}}</td>` +
                            `<td class="col-title">${{esc(r[0])}}</td>` +
                            `<td class="col-center col-mono">${{esc(r[1])}}</td>` +
                            `<td class="col-genre">${{esc(r[2])}}</td>` +
                            `<td class="col-center col-mono col-accent">${{esc(r[3])}}</td>` +
                            `<td class="col-center col-mono">${{fmtNum(r[4])}}</td>` +
                        `</tr>`;
                }}
                tbody.innerHTML = htmlStr;
                tbody.classList.remove("is-swapping");
                tableWrap.scrollTop = 0;
            }};

            if (animate) {{
                tbody.classList.add("is-swapping");
                setTimeout(draw, 90);
            }} else {{
                draw();
            }}

            const infoHtml = `Menampilkan <strong>${{fmtNum(start + 1)}}-${{fmtNum(end)}}</strong> dari <strong>${{fmtNum(total)}}</strong> film (arsip: ${{fmtNum(totalAll)}})`;
            infoTop.innerHTML = infoHtml;
            infoBot.innerHTML = infoHtml;

            const pillText = `${{page}} / ${{fmtNum(totalPages)}}`;
            pillTop.textContent = pillText;
            pillBot.textContent = pillText;

            const atStart = page <= 1;
            const atEnd = page >= totalPages;
            btnPrevTop.disabled = atStart;
            btnPrevBot.disabled = atStart;
            btnNextTop.disabled = atEnd;
            btnNextBot.disabled = atEnd;
        }}

        function goDelta(d) {{
            page += d;
            renderPage(true);
        }}

        btnPrevTop.addEventListener("click", () => goDelta(-1));
        btnPrevBot.addEventListener("click", () => goDelta(-1));
        btnNextTop.addEventListener("click", () => goDelta(1));
        btnNextBot.addEventListener("click", () => goDelta(1));

        sizeSel.addEventListener("change", () => {{
            pageSize = parseInt(sizeSel.value, 10) || 25;
            page = 1;
            renderPage(true);
        }});

        renderPage(false);
    </script>
    </body>
    </html>
    """
    components.html(table_html, height=635, scrolling=False)


def render_archive_table(frame: pd.DataFrame, start_index: int = 1) -> str:
    rows = []
    for offset, (_, row) in enumerate(frame.iterrows()):
        rank_no = start_index + offset
        year_txt = str(int(row["year"])) if pd.notna(row["year"]) else "-"
        rating_txt = f"{row['avg_rating']:.2f}" if pd.notna(row["avg_rating"]) else "-"
        count_txt = f"{int(row['rating_count']):,}" if pd.notna(row["rating_count"]) else "-"
        rows.append(
            f'<tr>'
            f'<td class="col-center col-mono col-muted">{rank_no:02d}</td>'
            f'<td class="col-title">{html.escape(str(row["clean_title"]))}</td>'
            f'<td class="col-center col-mono">{year_txt}</td>'
            f'<td class="col-genre">{html.escape(str(row["genre_str"]))}</td>'
            f'<td class="col-center col-mono col-accent">{rating_txt}</td>'
            f'<td class="col-center col-mono">{count_txt}</td>'
            f'</tr>'
        )
    return clean_html(f"""
    <div class="archive-table-wrap">
    <table class="archive-table">
    <thead>
    <tr>
    <th class="col-center" style="width: 64px;">No</th>
    <th>Judul</th>
    <th class="col-center" style="width: 100px;">Tahun</th>
    <th>Genre</th>
    <th class="col-center" style="width: 100px;">Rating</th>
    <th class="col-center" style="width: 110px;">Ulasan</th>
    </tr>
    </thead>
    <tbody>
    {"".join(rows)}
    </tbody>
    </table>
    </div>
    """)


def render_horizontal_bar_chart(
    items: list,
    title: str,
    subtitle: str,
    bar_color: str = "#C5A059",
    value_fmt: str = "int",
    max_val_override: float = None,
) -> str:
    if not items:
        return ""
    max_val = max_val_override if max_val_override is not None else max(v for _, v in items)
    max_val = max_val if max_val > 0 else 1
    rows = []
    for idx, (label, val) in enumerate(items):
        pct = max(0.0, min(100.0, (val / max_val) * 100))
        val_str = f"{val:.3f}" if value_fmt == "float3" else f"{int(val):,}"
        delay = idx * 0.045
        rows.append(
            f'<div class="hbar-row">'
            f'<div class="hbar-label" title="{html.escape(str(label))}">{html.escape(str(label))}</div>'
            f'<div class="hbar-track">'
            f'<div class="hbar-fill" style="width: {pct:.2f}%; background-color: {bar_color}; animation-delay: {delay:.2f}s;"></div>'
            f'</div>'
            f'<div class="hbar-val">{val_str}</div>'
            f'</div>'
        )
    return clean_html(f"""
    <div class="chart-card">
    <div class="chart-header">
    <div class="chart-title">{html.escape(title)}</div>
    <div class="chart-sub">{html.escape(subtitle)}</div>
    </div>
    <div class="hbar-list">
    {"".join(rows)}
    </div>
    </div>
    """)


def render_vertical_bar_chart(
    items: list,
    title: str,
    subtitle: str,
    bar_color: str = "#C5A059",
) -> str:
    if not items:
        return ""
    max_val = max(v for _, v in items)
    max_val = max_val if max_val > 0 else 1
    cols = []
    for idx, (label, val) in enumerate(items):
        pct = max(2.0, min(100.0, (val / max_val) * 100))
        delay = idx * 0.05
        cols.append(
            f'<div class="vbar-col">'
            f'<div class="vbar-val">{int(val):,}</div>'
            f'<div class="vbar-track">'
            f'<div class="vbar-fill" style="height: {pct:.2f}%; background-color: {bar_color}; animation-delay: {delay:.2f}s;"></div>'
            f'</div>'
            f'<div class="vbar-label">{html.escape(str(label))}</div>'
            f'</div>'
        )
    return clean_html(f"""
    <div class="chart-card">
    <div class="chart-header">
    <div class="chart-title">{html.escape(title)}</div>
    <div class="chart-sub">{html.escape(subtitle)}</div>
    </div>
    <div class="vbar-grid" style="grid-template-columns: repeat({len(items)}, minmax(0, 1fr));">
    {"".join(cols)}
    </div>
    </div>
    """)


# ==============================
# Editorial Cinema UI Styling & Motion
# ==============================
st.markdown(
    clean_html("""
    <style>
        /* Keyframes animasi halus */
        @keyframes fadeSlideUp {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        @keyframes growX {
            from {
                transform: scaleX(0);
                opacity: 0.35;
            }
            to {
                transform: scaleX(1);
                opacity: 1;
            }
        }
        @keyframes growY {
            from {
                transform: scaleY(0);
                opacity: 0.35;
            }
            to {
                transform: scaleY(1);
                opacity: 1;
            }
        }
        @keyframes cinemaBgDrift {
            0% {
                transform: scale(1.03) translate3d(0px, 0px, 0px);
            }
            35% {
                transform: scale(1.075) translate3d(-12px, -6px, 0px);
            }
            70% {
                transform: scale(1.06) translate3d(12px, 5px, 0px);
            }
            100% {
                transform: scale(1.03) translate3d(0px, 0px, 0px);
            }
        }
        @keyframes projectorVeilBreath {
            0%, 100% {
                opacity: 0.88;
            }
            50% {
                opacity: 1;
            }
        }

        /* Dasar halaman dengan latar belakang 3D film beranimasi halus */
        .stApp {
            background-color: #0E0E0F;
            color: #EAE6DF;
        }
        .stApp::before {
            content: "";
            position: fixed;
            inset: -3%;
            z-index: 0;
            pointer-events: none;
            background-image: url("__BG_DATA_URI__");
            background-size: cover;
            background-position: center center;
            background-repeat: no-repeat;
            animation: cinemaBgDrift 28s ease-in-out infinite;
            will-change: transform;
        }
        .stApp::after {
            content: "";
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            background:
                radial-gradient(ellipse at 22% 52%, rgba(197, 160, 89, 0.08) 0%, rgba(17, 17, 17, 0.45) 45%, rgba(12, 12, 13, 0.78) 100%),
                linear-gradient(180deg, rgba(13, 13, 14, 0.62) 0%, rgba(15, 15, 16, 0.56) 50%, rgba(11, 11, 12, 0.74) 100%);
            animation: projectorVeilBreath 9s ease-in-out infinite;
        }
        [data-testid="stAppViewContainer"] {
            z-index: 1;
            background: transparent !important;
        }
        [data-testid="stMain"],
        section.main {
            z-index: 1;
            background: transparent !important;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            pointer-events: none;
        }
        [data-testid="stHeader"] * {
            pointer-events: auto;
        }
        [data-testid="stSidebar"] {
            z-index: 999995 !important;
            background-color: rgba(18, 18, 19, 0.90) !important;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border-right: 1px solid rgba(197, 160, 89, 0.14);
        }
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"] {
            z-index: 999999 !important;
            opacity: 1 !important;
            visibility: visible !important;
            pointer-events: auto !important;
        }
        .block-container {
            max-width: 1120px;
            padding-top: 4.5rem !important;
            padding-bottom: 2rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
        }

        /* Hilangkan ikon anchor bawaan Streamlit pada heading */
        [data-testid="StyledLinkIconContainer"],
        .stMarkdown h1 a,
        .stMarkdown h2 a,
        .stMarkdown h3 a {
            display: none !important;
        }

        /* Interaksi halus pada widget Streamlit (tombol, tab, input, expander) */
        .stButton > button,
        .stDownloadButton > button {
            background-color: #1A1A1A !important;
            color: #EAE6DF !important;
            border: 1px solid #2E2E2E !important;
            border-radius: 6px !important;
            padding: 0.55rem 0.95rem !important;
            transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.2s ease,
                        background-color 0.2s ease,
                        color 0.2s ease,
                        box-shadow 0.2s ease !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background-color: #22201C !important;
            border-color: #C5A059 !important;
            color: #F7F4EE !important;
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.35);
        }
        .stButton > button:active,
        .stDownloadButton > button:active {
            transform: translateY(0);
        }

        /* Navigasi tab horizontal stateful (tampil seperti underline tabs, bisa berpindah otomatis dari sidebar) */
        section.main [data-testid="stRadio"] > div[role="radiogroup"],
        [data-testid="stMain"] [data-testid="stRadio"] > div[role="radiogroup"] {
            display: flex;
            flex-direction: row;
            gap: 1.75rem;
            border-bottom: 1px solid #262626;
            padding-bottom: 0;
            margin-bottom: 1.5rem;
        }
        section.main [data-testid="stRadio"] label[data-baseweb="radio"],
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] {
            background: transparent !important;
            padding: 0.65rem 0.15rem 0.75rem 0.15rem !important;
            margin: 0 !important;
            border-bottom: 2px solid transparent;
            cursor: pointer;
            transition: color 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
        }
        section.main [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child,
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
            display: none !important;
        }
        section.main [data-testid="stRadio"] label[data-baseweb="radio"] p,
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] p {
            color: #9A948A;
            font-size: 0.94rem;
            font-weight: 400;
            margin: 0;
            transition: color 0.2s ease;
        }
        section.main [data-testid="stRadio"] label[data-baseweb="radio"]:hover,
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
            transform: translateY(-1px);
        }
        section.main [data-testid="stRadio"] label[data-baseweb="radio"]:hover p,
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover p {
            color: #F5F2EB;
        }
        section.main [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked),
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
            border-bottom: 2px solid #C5A059;
        }
        section.main [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p,
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
            color: #C5A059;
            font-weight: 500;
        }

        /* Input & Selectbox hover/focus */
        .stTextInput > div > div,
        .stSelectbox > div > div,
        .stNumberInput > div > div,
        .stMultiSelect > div > div {
            transition: border-color 0.2s ease, background-color 0.2s ease !important;
        }
        .stTextInput > div > div:hover,
        .stSelectbox > div > div:hover,
        .stNumberInput > div > div:hover,
        .stMultiSelect > div > div:hover {
            border-color: #6B5A38 !important;
        }

        /* Sidebar brand */
        .sidebar-brand {
            border-bottom: 1px solid #2A2A2A;
            padding-bottom: 1rem;
            margin-bottom: 1.35rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] {
            margin-top: 0.25rem;
            margin-bottom: 1rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] > label {
            margin-bottom: 0.65rem !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: 0.65rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
            padding: 0.2rem 0.15rem;
            transition: transform 0.18s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
            transform: translateX(3px);
        }
        .sidebar-brand-title {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.3rem;
            color: #F5F2EB;
            letter-spacing: 0.04em;
        }
        .sidebar-brand-sub {
            font-size: 0.8rem;
            color: #8C867D;
            margin-top: 0.25rem;
        }
        .sidebar-label {
            font-size: 0.7rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #9A948A;
            margin-top: 1.4rem;
            margin-bottom: 0.6rem;
        }

        /* Masthead */
        .masthead {
            border-bottom: 1px solid #2A2A2A;
            padding-top: 0.25rem;
            padding-bottom: 1.25rem;
            margin-bottom: 1.15rem;
            animation: fadeSlideUp 0.45s ease-out;
        }
        .masthead-kicker {
            font-size: 0.74rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #C5A059;
            margin-bottom: 0.55rem;
            line-height: 1.4;
        }
        .masthead-title {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 2.2rem;
            font-weight: 400;
            color: #F5F2EB;
            margin: 0;
            line-height: 1.22;
        }
        .masthead-meta {
            font-size: 0.9rem;
            color: #9A948A;
            margin-top: 0.6rem;
            line-height: 1.5;
        }

        /* Kartu ringkasan arsip di sidebar */
        .sidebar-stats {
            background-color: #1B1B1B;
            border: 1px solid #2A2A2A;
            border-radius: 6px;
            padding: 0.85rem 0.9rem;
            margin-top: 0.35rem;
            margin-bottom: 0.6rem;
            transition: border-color 0.2s ease;
        }
        .sidebar-stats:hover {
            border-color: #C5A059;
        }
        .sidebar-stat-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.32rem 0;
            border-bottom: 1px solid #242424;
            font-size: 0.82rem;
        }
        .sidebar-stat-row:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }
        .sidebar-stat-row:first-child {
            padding-top: 0;
        }
        .sidebar-stat-key {
            color: #8E887E;
        }
        .sidebar-stat-val {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            color: #EAE6DF;
            text-align: center;
        }

        /* Panel detail film acuan */
        .query-panel {
            background-color: rgba(21, 21, 22, 0.84);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid #2A2A2A;
            border-left: 3px solid #C5A059;
            border-radius: 6px;
            padding: 1.35rem 1.6rem;
            margin-top: 1.4rem;
            margin-bottom: 1.8rem;
            animation: fadeSlideUp 0.4s ease-out;
            transition: border-color 0.22s ease, background-color 0.22s ease;
        }
        .query-panel:hover {
            border-color: #3E392E;
            border-left-color: #D7B46A;
            background-color: #1A1918;
        }
        .query-kicker {
            font-size: 0.7rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #C5A059;
            margin-bottom: 0.4rem;
        }
        .query-title {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.55rem;
            color: #F5F2EB;
            margin: 0 0 1rem 0;
            line-height: 1.3;
        }
        .query-meta-grid {
            display: grid;
            grid-template-columns: 110px 1fr 150px 140px;
            gap: 1rem;
            border-top: 1px solid #262626;
            padding-top: 0.95rem;
        }
        .query-meta-box {
            text-align: center;
            padding: 0.25rem 0.5rem;
        }
        .query-meta-box.align-left {
            text-align: left;
        }
        .query-meta-label {
            font-size: 0.68rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #8A847B;
            margin-bottom: 0.3rem;
        }
        .query-meta-val {
            font-size: 0.92rem;
            color: #F2EFE9;
            font-weight: 500;
            line-height: 1.4;
        }
        .query-meta-val.mono {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }

        /* Header daftar rekomendasi terstruktur */
        .rec-table-head {
            display: grid;
            grid-template-columns: 52px 1fr 90px 130px 170px;
            align-items: center;
            gap: 1rem;
            padding: 0.7rem 0.85rem;
            border-top: 1px solid #2A2A2A;
            border-bottom: 1px solid #2A2A2A;
            background-color: #161616;
            font-size: 0.7rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #8E887E;
            margin-top: 0.75rem;
        }
        .rec-table-head .center {
            text-align: center;
        }

        /* Baris hasil rekomendasi */
        .film-row {
            display: grid;
            grid-template-columns: 52px 1fr 90px 130px 170px;
            align-items: center;
            gap: 1rem;
            padding: 1.05rem 0.85rem;
            border-bottom: 1px solid #222222;
            border-left: 2px solid transparent;
            transition: background-color 0.2s ease,
                        transform 0.2s cubic-bezier(0.22, 1, 0.36, 1),
                        border-left-color 0.2s ease;
            animation: fadeSlideUp 0.4s ease-out both;
        }
        .film-row:hover {
            background-color: #1A1917;
            border-left-color: #C5A059;
            transform: translateX(4px);
        }
        .film-index {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.86rem;
            color: #858077;
            text-align: center;
        }
        .film-title {
            font-size: 1.02rem;
            font-weight: 500;
            color: #F2EFE9;
            line-height: 1.4;
        }
        .film-genres {
            font-size: 0.8rem;
            color: #8E8980;
            margin-top: 0.22rem;
            line-height: 1.4;
        }
        .film-year-cell {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.88rem;
            color: #CFC9BE;
            text-align: center;
        }
        .film-rating-cell {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.86rem;
            color: #C5A059;
            text-align: center;
            line-height: 1.35;
        }
        .film-rating-sub {
            display: block;
            font-size: 0.72rem;
            color: #837D74;
        }
        .film-sim-cell {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.38rem;
        }
        .film-score {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.9rem;
            color: #F2EFE9;
            text-align: center;
        }
        .film-meter {
            width: 110px;
            height: 4px;
            background-color: #2A2A2A;
            border-radius: 2px;
            overflow: hidden;
        }
        .film-meter-fill {
            height: 100%;
            background-color: #C5A059;
            border-radius: 2px;
            transform-origin: left center;
            animation: growX 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: filter 0.2s ease;
        }
        .film-row:hover .film-meter-fill {
            filter: brightness(1.18);
        }

        /* Anchor scroll agar bagian pencarian tampil pas di bawah bar atas */
        #search-section {
            scroll-margin-top: 4.6rem;
            height: 1px;
        }

        /* Judul sub-bagian */
        .sub-section {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.22rem;
            color: #F2EFE9;
            margin-top: 1.8rem;
            margin-bottom: 0.9rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid #262626;
            line-height: 1.35;
        }
        .empty-hint {
            background-color: #161616;
            border: 1px solid #262626;
            border-radius: 6px;
            padding: 1.35rem 1.55rem;
            color: #A59F95;
            font-size: 0.93rem;
            line-height: 1.65;
            margin-top: 1.15rem;
            margin-bottom: 0.5rem;
            transition: border-color 0.2s ease;
        }
        .empty-hint:hover {
            border-color: #3A352C;
        }

        /* Strip angka ringkasan (Tab Analisis) - rata tengah */
        .kpi-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            background-color: rgba(21, 21, 22, 0.84);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid #262626;
            border-radius: 8px;
            margin-bottom: 2rem;
            overflow: hidden;
        }
        .kpi-cell {
            padding: 1.25rem 1.1rem;
            border-right: 1px solid #262626;
            text-align: center;
            transition: background-color 0.22s ease, transform 0.22s ease;
        }
        .kpi-cell:last-child {
            border-right: none;
        }
        .kpi-cell:hover {
            background-color: #1D1B18;
        }
        .kpi-label {
            font-size: 0.7rem;
            letter-spacing: 0.13em;
            text-transform: uppercase;
            color: #8E887E;
            margin-bottom: 0.4rem;
        }
        .kpi-value {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 1.48rem;
            color: #F5F2EB;
            line-height: 1.3;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #7D776E;
            margin-top: 0.35rem;
        }

        /* Tabel arsip kustom (rata tengah untuk No, Tahun, Rating, Ulasan) */
        .archive-table-wrap {
            width: 100%;
            overflow-x: auto;
            border: 1px solid #262626;
            border-radius: 8px;
            background-color: rgba(20, 20, 21, 0.85);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            margin-top: 0.75rem;
            margin-bottom: 1.25rem;
        }
        .archive-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
        }
        .archive-table thead th {
            background-color: #1B1B1B;
            color: #9A948A;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            text-align: left;
            padding: 0.95rem 1rem;
            border-bottom: 1px solid #2C2C2C;
        }
        .archive-table tbody td {
            padding: 0.9rem 1rem;
            border-bottom: 1px solid #222222;
            color: #EAE6DF;
            vertical-align: middle;
            line-height: 1.45;
        }
        .archive-table tbody tr {
            transition: background-color 0.18s ease;
        }
        .archive-table tbody tr:last-child td {
            border-bottom: none;
        }
        .archive-table tbody tr:hover {
            background-color: #1F1D1A;
        }
        .archive-table .col-center {
            text-align: center !important;
        }
        .archive-table .col-mono {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.88rem;
        }
        .archive-table .col-muted {
            color: #847E75;
        }
        .archive-table .col-accent {
            color: #C5A059;
            font-weight: 500;
        }
        .archive-table .col-title {
            font-weight: 500;
            color: #F4F1EB;
        }
        .archive-table .col-genre {
            color: #9D978D;
            font-size: 0.84rem;
        }

        /* Kartu Grafik Kustom dengan Animasi Halus & Label Lurus */
        .chart-card {
            background-color: rgba(21, 21, 22, 0.84);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid #262626;
            border-radius: 8px;
            padding: 1.5rem 1.75rem 1.65rem 1.75rem;
            margin-bottom: 1.75rem;
            overflow-x: auto;
            transition: border-color 0.25s ease;
        }
        .chart-card:hover {
            border-color: #38332A;
        }
        .chart-header {
            margin-bottom: 1.35rem;
            padding-bottom: 0.8rem;
            border-bottom: 1px solid #242424;
        }
        .chart-title {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.2rem;
            color: #F5F2EB;
            line-height: 1.3;
        }
        .chart-sub {
            font-size: 0.82rem;
            color: #8A847B;
            margin-top: 0.3rem;
        }

        /* Grafik Horizontal (label 100% lurus) */
        .hbar-list {
            display: flex;
            flex-direction: column;
            gap: 0.65rem;
        }
        .hbar-row {
            display: grid;
            grid-template-columns: 165px 1fr 78px;
            align-items: center;
            gap: 1.1rem;
            padding: 0.38rem 0.55rem;
            border-radius: 5px;
            transition: background-color 0.2s ease, transform 0.2s ease;
        }
        .hbar-row:hover {
            background-color: #1F1D19;
            transform: translateX(3px);
        }
        .hbar-label {
            font-size: 0.88rem;
            color: #DDD7CC;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            text-align: left;
        }
        .hbar-track {
            width: 100%;
            height: 12px;
            background-color: #222222;
            border-radius: 3px;
            overflow: hidden;
        }
        .hbar-fill {
            height: 100%;
            border-radius: 3px;
            transform-origin: left center;
            animation: growX 0.85s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: filter 0.22s ease;
        }
        .hbar-row:hover .hbar-fill {
            filter: brightness(1.18);
        }
        .hbar-val {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.86rem;
            color: #C5A059;
            text-align: center;
        }

        /* Grafik Vertikal Full-Width (label sumbu X 100% lurus & rata tengah) */
        .vbar-grid {
            display: grid;
            gap: 0.75rem;
            min-width: 680px;
            align-items: end;
            padding-top: 0.5rem;
        }
        .vbar-col {
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 0.45rem 0.25rem;
            border-radius: 6px;
            transition: background-color 0.2s ease, transform 0.2s cubic-bezier(0.22, 1, 0.36, 1);
        }
        .vbar-col:hover {
            background-color: #1F1D1A;
            transform: translateY(-3px);
        }
        .vbar-val {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.78rem;
            color: #A8A298;
            text-align: center;
            margin-bottom: 0.55rem;
            white-space: nowrap;
            transition: color 0.2s ease;
        }
        .vbar-col:hover .vbar-val {
            color: #F5F2EB;
        }
        .vbar-track {
            width: 62%;
            max-width: 44px;
            height: 210px;
            background-color: #202020;
            border-radius: 4px 4px 2px 2px;
            display: flex;
            align-items: flex-end;
            overflow: hidden;
        }
        .vbar-fill {
            width: 100%;
            border-radius: 4px 4px 0 0;
            transform-origin: bottom center;
            animation: growY 0.9s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: filter 0.22s ease;
        }
        .vbar-col:hover .vbar-fill {
            filter: brightness(1.2);
        }
        .vbar-label {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.82rem;
            color: #D8D2C7;
            text-align: center;
            margin-top: 0.65rem;
            white-space: nowrap;
        }

        /* Responsif untuk layar lebih sempit agar tidak memaksa */
        @media (max-width: 820px) {
            .kpi-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .query-meta-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .rec-table-head,
            .film-row {
                grid-template-columns: 40px 1fr 75px 115px;
            }
            .rec-table-head > :nth-child(4),
            .film-row > :nth-child(4) {
                display: none;
            }
        }
    </style>
    """.replace("__BG_DATA_URI__", bg_data_uri)),
    unsafe_allow_html=True,
)

# ==============================
# Sidebar
# ==============================
total_movies = df["title"].nunique()

with st.sidebar:
    st.markdown(
        clean_html("""
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">CineArchive</div>
            <div class="sidebar-brand-sub">Content-Based Recommender</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    search_mode = st.radio(
        "Mode pencarian",
        options=["Ketik judul", "Pilih dari daftar"],
        index=0,
        on_change=go_to_recommendations,
    )

    num_recommendations = st.number_input(
        "Jumlah rekomendasi",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
        on_change=go_to_recommendations,
    )

    st.markdown("<div class='sidebar-label'>Eksplorasi Cepat</div>", unsafe_allow_html=True)
    st.button("Pilih film acak", on_click=pick_random_movie, use_container_width=True)

    if st.session_state["search_history"]:
        st.markdown("<div class='sidebar-label'>Riwayat Pencarian</div>", unsafe_allow_html=True)
        for hist_idx, hist_title in enumerate(st.session_state["search_history"][:5]):
            st.button(
                hist_title,
                key=f"hist_{hist_idx}",
                on_click=set_movie_query,
                args=(hist_title,),
                use_container_width=True,
            )

    st.markdown("<div class='sidebar-label'>Ringkasan Arsip</div>", unsafe_allow_html=True)
    st.markdown(
        clean_html(f"""
        <div class="sidebar-stats">
            <div class="sidebar-stat-row">
                <span class="sidebar-stat-key">Total film</span>
                <span class="sidebar-stat-val">{total_movies:,}</span>
            </div>
            <div class="sidebar-stat-row">
                <span class="sidebar-stat-key">Kategori genre</span>
                <span class="sidebar-stat-val">{len(all_unique_genres)}</span>
            </div>
            <div class="sidebar-stat-row">
                <span class="sidebar-stat-key">Ulasan pengguna</span>
                <span class="sidebar-stat-val">{total_ratings:,}</span>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    st.markdown("<div class='sidebar-label'>Informasi Model</div>", unsafe_allow_html=True)
    st.caption(
        "Fitur: TF-IDF (judul dan genre)\n\n"
        "Algoritma: Nearest Neighbors (Cosine)\n\n"
        f"Data latih: {X.shape[0]:,} baris"
    )

# ==============================
# Masthead
# ==============================
st.markdown(
    clean_html("""
    <div class="masthead">
        <div class="masthead-kicker">Arsip &amp; Sistem Rekomendasi Film</div>
        <h1 class="masthead-title">Content-Based Movie Recommendation</h1>
        <div class="masthead-meta">
            Pencocokan kemiripan film berdasarkan struktur judul dan komposisi genre.
        </div>
    </div>
    """),
    unsafe_allow_html=True,
)

# Galeri Poster 3D Coverflow tepat di bawah Masthead
render_coverflow_gallery(featured_gallery_items, height=390)

# ==============================
# Navigasi Tab Utama (Stateful)
# ==============================
st.markdown('<div id="search-section"></div>', unsafe_allow_html=True)
active_tab = st.radio(
    "Navigasi",
    options=["Rekomendasi Film", "Eksplorasi Katalog", "Analisis Dataset"],
    horizontal=True,
    label_visibility="collapsed",
    key="active_tab",
)

# ------------------------------
# TAB 1: Rekomendasi Film
# ------------------------------
if active_tab == "Rekomendasi Film":
    if search_mode == "Ketik judul":
        if "movie_text_input" not in st.session_state:
            st.session_state["movie_text_input"] = st.session_state["selected_movie"]
        movie_input = st.text_input(
            "Judul film",
            key="movie_text_input",
            placeholder="Ketik judul film, contoh: Paranormal Activity",
            on_change=trigger_scroll_to_search,
        )
        st.session_state["selected_movie"] = movie_input
    else:
        default_idx = 0
        if st.session_state["selected_movie"] in all_unique_titles:
            default_idx = all_unique_titles.index(st.session_state["selected_movie"]) + 1
        chosen = st.selectbox(
            "Pilih judul film dari arsip",
            options=[""] + all_unique_titles,
            index=default_idx,
            format_func=lambda x: "Pilih judul film..." if x == "" else x,
            on_change=trigger_scroll_to_search,
        )
        movie_input = chosen
        st.session_state["selected_movie"] = chosen

    if not movie_input:
        st.markdown("<div class='sub-section' style='margin-top: 0.75rem;'>Pilih Cepat dari Sorotan</div>", unsafe_allow_html=True)
        row1 = featured_gallery_items[:4]
        row2 = featured_gallery_items[4:]
        cols1 = st.columns(len(row1))
        for col, item in zip(cols1, row1):
            with col:
                st.button(
                    item["display_title"],
                    key=f"sample_{item['dataset_title']}",
                    on_click=set_movie_query,
                    args=(item["dataset_title"],),
                    use_container_width=True,
                )
        if row2:
            cols2 = st.columns(len(row2))
            for col, item in zip(cols2, row2):
                with col:
                    st.button(
                        item["display_title"],
                        key=f"sample_{item['dataset_title']}",
                        on_click=set_movie_query,
                        args=(item["dataset_title"],),
                        use_container_width=True,
                    )
    else:
        recs, msg = recommend_movies(movie_input, num_recommendations)

        if msg and "Film tidak ditemukan" in msg:
            st.warning(msg)
            query_norm = to_norm(movie_input)
            suggestions = get_close_matches(query_norm, list(norm_to_index.keys()), n=5, cutoff=0.6)
            if suggestions:
                st.caption("Pilih salah satu judul terdekat:")
                sug_cols = st.columns(len(suggestions))
                for col, s in zip(sug_cols, suggestions):
                    suggested_title = df["title"].iloc[norm_to_index[s]]
                    with col:
                        st.button(
                            suggested_title,
                            key=f"sug_{suggested_title}",
                            on_click=set_movie_query,
                            args=(suggested_title,),
                            use_container_width=True,
                        )

        elif recs:
            matched_title = df["title"].iloc[norm_to_index[to_norm(movie_input)]]

            if matched_title in st.session_state["search_history"]:
                st.session_state["search_history"].remove(matched_title)
            st.session_state["search_history"].insert(0, matched_title)
            st.session_state["search_history"] = st.session_state["search_history"][:5]

            # Panel profil film acuan
            q_info = title_meta.get(matched_title, {})
            q_year = str(int(q_info["year"])) if pd.notna(q_info.get("year")) else "-"
            q_genre = html.escape(q_info.get("genre_str", "Tanpa genre"))
            q_rating = f"{q_info['avg_rating']:.2f} / 5.00" if q_info.get("avg_rating") is not None else "-"
            q_count = f"{int(q_info['rating_count']):,}" if q_info.get("rating_count") is not None else "-"

            st.markdown(
                clean_html(f"""
                <div class="query-panel">
                    <div class="query-kicker">Film Acuan</div>
                    <div class="query-title">{html.escape(matched_title)}</div>
                    <div class="query-meta-grid">
                        <div class="query-meta-box">
                            <div class="query-meta-label">Tahun</div>
                            <div class="query-meta-val mono">{q_year}</div>
                        </div>
                        <div class="query-meta-box align-left">
                            <div class="query-meta-label">Genre</div>
                            <div class="query-meta-val">{q_genre}</div>
                        </div>
                        <div class="query-meta-box">
                            <div class="query-meta-label">Rating Rata-rata</div>
                            <div class="query-meta-val mono">{q_rating}</div>
                        </div>
                        <div class="query-meta-box">
                            <div class="query-meta-label">Jumlah Ulasan</div>
                            <div class="query-meta-val mono">{q_count}</div>
                        </div>
                    </div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            # Judul & header daftar rekomendasi
            st.markdown(
                clean_html(f"""
                <div class="sub-section" style="margin-top: 0.5rem;">
                    {len(recs)} Rekomendasi untuk &ldquo;{html.escape(remove_year_from_title(movie_input))}&rdquo;
                </div>
                <div class="rec-table-head">
                    <div class="center">No</div>
                    <div>Judul &amp; Genre</div>
                    <div class="center">Tahun</div>
                    <div class="center">Rating</div>
                    <div class="center">Similarity</div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            rows_html = []
            export_rows = []
            for i, (title, sim) in enumerate(recs, start=1):
                sim_pct = max(0.0, min(100.0, sim * 100))
                info = title_meta.get(title, {})
                year_val = info.get("year")
                year_str = str(int(year_val)) if pd.notna(year_val) else "-"
                genres = info.get("genre_list", [])
                genre_text = " &middot; ".join(html.escape(g) for g in genres) if genres else "Tanpa genre"
                avg_r = info.get("avg_rating")
                cnt_r = info.get("rating_count")
                if avg_r is not None and cnt_r is not None:
                    rating_html = f"{avg_r:.2f}<span class='film-rating-sub'>{int(cnt_r):,} ulasan</span>"
                else:
                    rating_html = "-"

                delay = i * 0.04
                rows_html.append(
                    clean_html(f"""
                    <div class="film-row" style="animation-delay: {delay:.2f}s;">
                        <div class="film-index">{i:02d}</div>
                        <div>
                            <div class="film-title">{html.escape(title)}</div>
                            <div class="film-genres">{genre_text}</div>
                        </div>
                        <div class="film-year-cell">{year_str}</div>
                        <div class="film-rating-cell">{rating_html}</div>
                        <div class="film-sim-cell">
                            <span class="film-score">{sim:.3f}</span>
                            <div class="film-meter">
                                <div class="film-meter-fill" style="width: {sim_pct:.1f}%; animation-delay: {delay + 0.1:.2f}s;"></div>
                            </div>
                        </div>
                    </div>
                    """)
                )
                export_rows.append(
                    {
                        "Peringkat": i,
                        "Judul": title,
                        "Tahun": int(year_val) if pd.notna(year_val) else None,
                        "Genre": info.get("genre_str", ""),
                        "Rating Rata-rata": avg_r,
                        "Jumlah Ulasan": int(cnt_r) if cnt_r is not None else None,
                        "Similarity": round(sim, 4),
                    }
                )

            st.markdown("\n".join(rows_html), unsafe_allow_html=True)

            # Grafik perbandingan similarity (horizontal, lurus, beranimasi) & Unduh CSV
            export_df = pd.DataFrame(export_rows)
            st.write("")
            col_chart, col_actions = st.columns([3.2, 1])
            with col_chart:
                with st.expander("Lihat grafik perbandingan skor similarity"):
                    sim_items = [(row["Judul"], row["Similarity"]) for row in export_rows]
                    st.markdown(
                        render_horizontal_bar_chart(
                            items=sim_items,
                            title="Perbandingan Skor Similarity",
                            subtitle="Skala cosine similarity (0.000 hingga 1.000)",
                            bar_color="#C5A059",
                            value_fmt="float3",
                            max_val_override=1.0,
                        ),
                        unsafe_allow_html=True,
                    )
            with col_actions:
                csv_bytes = export_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Unduh hasil (CSV)",
                    data=csv_bytes,
                    file_name=f"rekomendasi_{to_norm(matched_title).replace(' ', '_')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        if msg and "Tidak ada rekomendasi" in msg:
            st.info(msg)

# ------------------------------
# TAB 2: Eksplorasi Katalog
# ------------------------------
elif active_tab == "Eksplorasi Katalog":
    st.markdown("<div class='sub-section' style='margin-top: 0.25rem;'>Filter Arsip Film</div>", unsafe_allow_html=True)

    f_col1, f_col2, f_col3 = st.columns([2, 2, 1.3])
    with f_col1:
        cat_query = st.text_input(
            "Cari judul",
            placeholder="Ketik sebagian judul film...",
            key="cat_search",
        )
    with f_col2:
        available_genres = [
            g for g in all_unique_genres if g not in st.session_state["selected_genres"]
        ]
        st.selectbox(
            "Filter genre",
            options=[""] + available_genres,
            key="genre_picker",
            on_change=on_genre_pick,
            format_func=lambda x: (
                "Pilih genre untuk menambahkan..."
                if x == ""
                else x
            ),
        )
    with f_col3:
        sort_by = st.selectbox(
            "Urutkan berdasarkan",
            options=["Rating tertinggi", "Paling banyak diulas", "Judul (A-Z)", "Tahun terbaru"],
        )

    cat_genres = st.session_state["selected_genres"]
    if cat_genres:
        st.caption("Genre aktif (klik untuk menghapus):")
        chips = list(cat_genres)
        per_row = 5
        for start in range(0, len(chips), per_row):
            chunk = chips[start : start + per_row]
            show_reset = (start + per_row >= len(chips)) and len(chips) > 1
            col_count = len(chunk) + (1 if show_reset else 0)
            chip_cols = st.columns(max(col_count, 5))
            for idx_c, genre_item in enumerate(chunk):
                with chip_cols[idx_c]:
                    st.button(
                        f"{genre_item}  ×",
                        key=f"rm_genre_{genre_item}",
                        on_click=remove_genre,
                        args=(genre_item,),
                        use_container_width=True,
                    )
            if show_reset:
                with chip_cols[len(chunk)]:
                    st.button(
                        "Reset genre",
                        key="clear_all_genres",
                        on_click=clear_genres,
                        use_container_width=True,
                    )

    valid_years = catalog_df["year"].dropna()
    min_yr, max_yr = int(valid_years.min()), int(valid_years.max())
    yr_col1, yr_col2 = st.columns([2.5, 1.5])
    with yr_col1:
        year_range = st.slider(
            "Rentang tahun rilis",
            min_value=min_yr,
            max_value=max_yr,
            value=(min_yr, max_yr),
        )
    with yr_col2:
        min_reviews = st.number_input(
            "Minimal jumlah ulasan",
            min_value=0,
            max_value=300,
            value=0,
            step=5,
        )

    filtered = catalog_df.copy()
    if cat_query:
        filtered = filtered[filtered["clean_title"].str.contains(cat_query, case=False, na=False)]
    if cat_genres:
        filtered = filtered[
            filtered["genre_list"].apply(lambda gs: all(g in gs for g in cat_genres))
        ]
    filtered = filtered[
        filtered["year"].isna()
        | ((filtered["year"] >= year_range[0]) & (filtered["year"] <= year_range[1]))
    ]
    if min_reviews > 0:
        filtered = filtered[filtered["rating_count"] >= min_reviews]

    if sort_by == "Rating tertinggi":
        filtered = filtered.sort_values(["avg_rating", "rating_count"], ascending=[False, False])
    elif sort_by == "Paling banyak diulas":
        filtered = filtered.sort_values(["rating_count", "avg_rating"], ascending=[False, False])
    elif sort_by == "Tahun terbaru":
        filtered = filtered.sort_values(["year", "avg_rating"], ascending=[False, False])
    else:
        filtered = filtered.sort_values("clean_title", ascending=True)

    total_filtered = len(filtered)
    st.write("")
    if total_filtered == 0:
        st.info("Tidak ada film yang cocok dengan kriteria filter.")
    else:
        render_interactive_catalog_table(filtered, total_all=len(catalog_df))

# ------------------------------
# TAB 3: Analisis Dataset
# ------------------------------
elif active_tab == "Analisis Dataset":
    valid_years_all = catalog_df["year"].dropna()
    st.markdown(
        clean_html(f"""
        <div class="kpi-strip">
            <div class="kpi-cell">
                <div class="kpi-label">Total Film Unik</div>
                <div class="kpi-value">{total_movies:,}</div>
                <div class="kpi-sub">Sinkron dengan model</div>
            </div>
            <div class="kpi-cell">
                <div class="kpi-label">Total Ulasan</div>
                <div class="kpi-value">{total_ratings:,}</div>
                <div class="kpi-sub">Dari dataset ratings.csv</div>
            </div>
            <div class="kpi-cell">
                <div class="kpi-label">Rata-rata Rating</div>
                <div class="kpi-value">{overall_avg_rating:.2f}</div>
                <div class="kpi-sub">Skala 0.5 hingga 5.0</div>
            </div>
            <div class="kpi-cell">
                <div class="kpi-label">Rentang Tahun</div>
                <div class="kpi-value">{int(valid_years_all.min())}-{int(valid_years_all.max())}</div>
                <div class="kpi-sub">{len(all_unique_genres)} kategori genre</div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    # Grafik 1 (Full-width horizontal): 12 Genre Paling Banyak — label 100% lurus & presisi
    genre_counts = (
        catalog_df.explode("genre_list")["genre_list"]
        .dropna()
        .value_counts()
        .head(12)
    )
    st.markdown(
        render_horizontal_bar_chart(
            items=list(genre_counts.items()),
            title="12 Genre Paling Banyak",
            subtitle="Jumlah kemunculan masing-masing genre di seluruh katalog film",
            bar_color="#C5A059",
            value_fmt="int",
        ),
        unsafe_allow_html=True,
    )

    # Grafik 2 (Full-width vertikal): Distribusi Rating Pengguna — label 100% lurus
    rating_items = [(f"{float(k):.1f}", int(v)) for k, v in rating_dist.items()]
    st.markdown(
        render_vertical_bar_chart(
            items=rating_items,
            title="Distribusi Rating Pengguna",
            subtitle="Sebaran skor penilaian pengguna dari 0.5 hingga 5.0",
            bar_color="#9E2A2B",
        ),
        unsafe_allow_html=True,
    )

    # Grafik 3 (Full-width vertikal): Jumlah Film per Dekade — label 100% lurus
    decades_series = (
        (catalog_df["year"].dropna().astype(int) // 10 * 10)
        .astype(str)
        .add("s")
        .value_counts()
        .sort_index()
    )
    st.markdown(
        render_vertical_bar_chart(
            items=list(decades_series.items()),
            title="Jumlah Film per Dekade",
            subtitle="Perkembangan jumlah rilis film dari dekade 1900-an hingga 2010-an",
            bar_color="#C5A059",
        ),
        unsafe_allow_html=True,
    )

    # Tabel 10 Film Rating Tertinggi (rata tengah untuk No, Tahun, Rating, Ulasan)
    st.markdown(
        "<div class='sub-section'>10 Film dengan Rating Tertinggi (Minimal 50 Ulasan)</div>",
        unsafe_allow_html=True,
    )
    top_rated = (
        catalog_df[catalog_df["rating_count"] >= 50]
        .sort_values(["avg_rating", "rating_count"], ascending=[False, False])
        .head(10)
    )
    st.markdown(render_archive_table(top_rated, start_index=1), unsafe_allow_html=True)

# Auto-scroll halus ke bagian pencarian saat pengguna menekan kontrol pencarian
if st.session_state.get("scroll_to_search"):
    st.session_state["scroll_to_search"] = False
    nonce = st.session_state["scroll_nonce"]
    should_focus = "true" if (active_tab == "Rekomendasi Film" and search_mode == "Ketik judul") else "false"
    components.html(
        f"""
        <script>
            // nonce: {nonce}
            (function() {{
                const doc = window.parent.document;
                function scrollToSearch() {{
                    const anchor = doc.getElementById("search-section");
                    if (anchor) {{
                        anchor.scrollIntoView({{ behavior: "smooth", block: "start" }});
                    }}
                    if ({should_focus}) {{
                        const input = doc.querySelector('input[aria-label="Judul film"]');
                        if (input) {{
                            input.focus({{ preventScroll: true }});
                        }}
                    }}
                }}
                setTimeout(scrollToSearch, 90);
            }})();
        </script>
        """,
        height=0,
    )
