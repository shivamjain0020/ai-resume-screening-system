"""
utils.py - NLP Preprocessing + Hybrid Scoring Engine
=====================================================
Uses a WEIGHTED combination of:
  1. TF-IDF cosine similarity          (40%)
  2. Keyword / bigram overlap           (35%)
  3. Skill coverage ratio               (25%)

This produces scores that actually differ meaningfully between resumes.
"""

import re
import nltk
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── NLTK bootstrap ────────────────────────────────────────────────────────────
def _ensure_nltk():
    import os
    d = os.path.join(os.path.expanduser("~"), "nltk_data")
    os.makedirs(d, exist_ok=True)
    for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.download(pkg, download_dir=d, quiet=True)
        except Exception:
            pass

_ensure_nltk()

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

# Technical / domain stop-words that carry no signal
_EXTRA_STOPS = {
    "experience", "work", "knowledge", "ability", "strong", "good",
    "excellent", "understanding", "familiarity", "including", "use",
    "using", "used", "year", "years", "team", "role", "position",
    "required", "requirement", "preferred", "plus", "also", "well",
    "must", "need", "needs", "will", "responsibilities", "qualifications",
}
STOP_WORDS |= _EXTRA_STOPS


# ── Text cleaning ─────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\+?\d[\d\s\-().]{7,}\d", " ", text)
    text = re.sub(r"[^\w\s\+#]", " ", text)   # keep + and # for C++, C#
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize(text: str) -> list[str]:
    """Clean + tokenize + lemmatize, removing stopwords."""
    cleaned = clean_text(text)
    try:
        tokens = word_tokenize(cleaned)
    except Exception:
        tokens = cleaned.split()
    return [
        LEMMATIZER.lemmatize(t)
        for t in tokens
        if t not in STOP_WORDS and len(t) >= 2
    ]


def preprocess(text: str) -> str:
    """Return a single string of lemmatized tokens (for TF-IDF)."""
    return " ".join(_tokenize(text))


# ── Component 1: TF-IDF cosine similarity ─────────────────────────────────────
def _tfidf_similarity(resume_text: str, jd_text: str) -> float:
    r = preprocess(resume_text)
    j = preprocess(jd_text)
    if not r or not j:
        return 0.0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
        mat = vec.fit_transform([r, j])
        return float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
    except Exception:
        return 0.0


# ── Component 2: Keyword overlap (Jaccard on important n-grams) ───────────────
def _keyword_overlap(resume_text: str, jd_text: str) -> float:
    """
    Extract top TF-IDF terms from the JD, then measure what fraction
    appear in the resume. Penalises resumes that simply miss key words.
    """
    jd_proc = preprocess(jd_text)
    res_proc = preprocess(resume_text)
    if not jd_proc or not res_proc:
        return 0.0

    try:
        # Get top 40 JD keywords by TF-IDF weight
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=500, sublinear_tf=True)
        vec.fit([jd_proc])
        feature_names = vec.get_feature_names_out()
        jd_weights    = vec.transform([jd_proc]).toarray()[0]
        top_idx       = np.argsort(jd_weights)[::-1][:40]
        jd_keywords   = set(feature_names[i] for i in top_idx if jd_weights[i] > 0)

        # Check which appear in resume (word/phrase presence)
        resume_words  = set(res_proc.split())
        # for bigrams, check both words present
        matched = 0
        for kw in jd_keywords:
            parts = kw.split()
            if len(parts) == 1:
                matched += 1 if kw in resume_words else 0
            else:
                matched += 1 if all(p in resume_words for p in parts) else 0

        return matched / max(len(jd_keywords), 1)
    except Exception:
        return 0.0


# ── Component 3: Skill coverage ───────────────────────────────────────────────
def _skill_coverage(resume_skills: list[str], jd_skills: list[str]) -> float:
    """What fraction of JD skills does the resume cover?"""
    if not jd_skills:
        return 0.5   # neutral if JD has no detectable skills
    matched = len(set(resume_skills) & set(jd_skills))
    return matched / len(jd_skills)


# ── Master scoring function ───────────────────────────────────────────────────
def compute_match_score(
    resume_text: str,
    jd_text: str,
    resume_skills: list[str] | None = None,
    jd_skills: list[str] | None = None,
) -> float:
    """
    Hybrid match score (0.0 – 1.0):
      40% TF-IDF cosine similarity
      35% JD-keyword coverage
      25% skill coverage ratio
    """
    if not resume_text or not jd_text:
        return 0.0

    w_tfidf   = 0.40
    w_keyword = 0.35
    w_skill   = 0.25

    tfidf_score   = _tfidf_similarity(resume_text, jd_text)
    keyword_score = _keyword_overlap(resume_text, jd_text)

    if resume_skills is not None and jd_skills is not None:
        skill_score = _skill_coverage(resume_skills, jd_skills)
    else:
        skill_score = keyword_score   # fallback

    combined = (w_tfidf   * tfidf_score
              + w_keyword * keyword_score
              + w_skill   * skill_score)

    # Clamp to [0, 1]
    return float(round(min(max(combined, 0.0), 1.0), 4))


# ── Match label ───────────────────────────────────────────────────────────────
def get_match_label(score: float) -> tuple[str, str]:
    pct = score * 100
    if   pct >= 80: return "Excellent Match 🎯", "#22c55e"
    elif pct >= 60: return "Good Match ✅",       "#84cc16"
    elif pct >= 40: return "Average Match ⚠️",   "#f59e0b"
    else:           return "Poor Match ❌",        "#ef4444"


# ── Top keywords ─────────────────────────────────────────────────────────────
def extract_top_keywords(text: str, top_n: int = 20) -> list[str]:
    processed = preprocess(text)
    if not processed:
        return []
    try:
        vec  = TfidfVectorizer(ngram_range=(1, 2), max_features=500, sublinear_tf=True)
        mat  = vec.fit_transform([processed])
        scores = zip(vec.get_feature_names_out(), mat.toarray()[0])
        return [t for t, _ in sorted(scores, key=lambda x: x[1], reverse=True)[:top_n]]
    except Exception:
        return []


# ── Section detector ──────────────────────────────────────────────────────────
def detect_resume_sections(text: str) -> dict[str, bool]:
    """Detect whether common resume sections are present."""
    lower = text.lower()
    return {
        "Summary / Objective":  bool(re.search(r"\b(summary|objective|profile|about)\b", lower)),
        "Work Experience":       bool(re.search(r"\b(experience|employment|work history|career)\b", lower)),
        "Education":             bool(re.search(r"\b(education|degree|university|college|bachelor|master|phd)\b", lower)),
        "Skills":                bool(re.search(r"\b(skill|technical|competenc|proficien)\b", lower)),
        "Projects":              bool(re.search(r"\b(project|portfolio|built|developed|created)\b", lower)),
        "Certifications":        bool(re.search(r"\b(certif|licens|aws|azure|google cloud|pmp)\b", lower)),
        "Contact Info":          bool(re.search(r"(@|linkedin|github|phone|\+\d)", lower)),
    }
