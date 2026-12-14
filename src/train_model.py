"""
CADANGAN — membuat ulang file model untuk app.py:
    tfidf_title.pkl, tfidf_genre.pkl, nn_model.pkl, titles_index.csv

Pakai file ini HANYA jika file .pkl dari Google Drive asisten tidak bisa di-load
(misalnya error karena versi scikit-learn berbeda). Butuh movies.csv dan ratings.csv.

Cara pakai (dari folder src):  python train_model.py
"""
import re
import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


def remove_year_from_title(title: str) -> str:
    return re.sub(r"\(\d{4}\)", "", str(title)).strip()


def to_norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())


# 1) Load & preprocessing — HARUS sama persis dengan load_data_and_model() di app.py
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")
df = pd.merge(movies, ratings, on="movieId")
df = df.drop(columns=["timestamp", "userId", "rating"], errors="ignore")
df = df.drop_duplicates(subset=["movieId"]).reset_index(drop=True)
df["title"] = df["title"].apply(remove_year_from_title)
df["genre"] = df["genres"].apply(lambda x: str(x).split("|"))
df = df.drop(columns=["genres"], errors="ignore")
print("Jumlah film:", len(df))

# 2) Fitur teks: TF-IDF judul + TF-IDF genre, lalu digabung (hstack)
tfidf_title = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")   # angka (mis. "2" di sekuel) ikut dihitung
tfidf_genre = TfidfVectorizer(token_pattern=r"[^ ]+")   # genre seperti "Sci-Fi" tetap 1 token
X_title = tfidf_title.fit_transform(df["title"])
X_genre = tfidf_genre.fit_transform(df["genre"].apply(lambda xs: " ".join(xs)))
X = hstack([X_title, X_genre]).tocsr()

# 3) Model: NearestNeighbors dengan jarak cosine (similarity = 1 - distance)
nn = NearestNeighbors(metric="cosine", algorithm="brute")
nn.fit(X)

# 4) Simpan artefak
joblib.dump(tfidf_title, "tfidf_title.pkl")
joblib.dump(tfidf_genre, "tfidf_genre.pkl")
joblib.dump(nn, "nn_model.pkl")
pd.DataFrame({"training_index": range(len(df)), "movieId": df["movieId"], "title": df["title"]}) \
    .to_csv("titles_index.csv", index=False)
print("Selesai: tfidf_title.pkl, tfidf_genre.pkl, nn_model.pkl, titles_index.csv")
