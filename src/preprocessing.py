"""Reusable Hindi & Hinglish text preprocessing pipeline.

Design principles:
- Unicode NFC normalization to preserve Devanagari vowel signs (matras).
- Remove HTML entities/tags and URLs while preserving sentiment-bearing emojis.
- Preserve critical negations in Hindi, Hinglish, and English (e.g., nahi, nhi, नहीं).
- Normalize elongated informal spellings (e.g., 'acchaaaa' -> 'acchaa').
- Never translate Hinglish to English during default preprocessing.
- Detect script category (Devanagari / Roman / Mixed / Other) for analysis.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Iterable

import pandas as pd

# Regex patterns
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#(\w+)", re.UNICODE)
MULTISPACE_RE = re.compile(r"\s+")
ELONGATED_CHAR_RE = re.compile(r"(.)\1{2,}", re.UNICODE)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")
# Broad Unicode emoji pattern
EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\U00002600-\U000026FF"
    "]",
    flags=re.UNICODE,
)
PUNCT_KEEP_RE = re.compile(r"[^\w\s\u0900-\u097F!?'"
                           "\U0001F600-\U0001F64F"
                           "\U0001F300-\U0001F5FF"
                           "\U0001F680-\U0001F6FF"
                           "\U0001F1E0-\U0001F1FF"
                           "\U00002700-\U000027BF"
                           "\U0001F900-\U0001F9FF"
                           "\U0001FA70-\U0001FAFF"
                           "\U00002600-\U000026FF]",
                           flags=re.UNICODE)

# Critical sentiment negations — MUST NEVER be removed as stopwords
NEGATION_WORDS = frozenset({
    # Hinglish / Romanized Hindi
    "nahi", "nhi", "nahin", "nai", "na", "naa", "mat", "bilkul",
    "kabhi", "kuch", "bina", "nah",
    # Devanagari Hindi
    "नहीं", "नही", "ना", "मत", "कभी", "बिना", "बिल्कुल",
    # English
    "no", "not", "never", "neither", "nor", "none", "nothing",
    "dont", "don't", "didnt", "didn't", "isnt", "isn't", "wasnt", "wasn't",
    "cant", "can't", "wont", "won't", "wouldnt", "wouldn't", "shouldnt", "shouldn't",
    "hardly", "without", "barely", "bad", "worst", "bekar", "bakwas", "bakwaas",
})

# Conservative multilingual stopwords (negations explicitly excluded)
STOPWORDS_EN = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "of", "in", "to", "for", "on", "at", "by", "from", "with", "about", "as",
    "into", "like", "through", "after", "over", "between", "out", "against",
    "during", "before", "under", "around", "among", "and", "or", "if", "then",
    "than", "so", "such", "both", "each", "few", "more", "most", "other", "some",
    "this", "that", "these", "those", "it", "its", "he", "him", "his", "she",
    "her", "they", "them", "their", "we", "our", "you", "your", "i", "me", "my",
    "do", "does", "did", "have", "has", "had", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "here", "there", "where", "when",
    "what", "which", "who", "whom", "how", "also", "just", "only", "very",
}

STOPWORDS_HINGLISH = {
    "hai", "hain", "ho", "hota", "hoti", "hote", "hua", "hui", "hue", "tha",
    "thi", "the", "raha", "rahi", "rahe", "kar", "karo", "karna", "karta",
    "karti", "karte", "kiya", "kiye", "ki", "ka", "ke", "ko", "se", "me", "mein",
    "par", "pe", "tak", "aur", "ya", "toh", "to", "bhi", "hi", "ye", "yeh", "wo",
    "woh", "vo", "is", "us", "in", "un", "ek", "koi", "kya", "kyu", "kyun", "kese",
    "kaise", "kab", "kaha", "kahan", "ab", "abhi", "fir", "phir", "jab", "tab",
    "jis", "unke", "mere", "meri", "mera", "tera", "teri", "tere", "hum", "tum",
    "aap", "apna", "apni", "apne", "wala", "wali", "wale", "ne", "sa", "si",
    "sirf", "bhai", "yaar", "ji",
}

STOPWORDS_HINDI = {
    "है", "हैं", "था", "थी", "थे", "हो", "हुआ", "हुई", "हुए", "होता", "होती", "होते",
    "का", "की", "के", "को", "में", "से", "पर", "तक", "ने", "और", "या", "तो", "भी",
    "ही", "यह", "वह", "ये", "वे", "इस", "उस", "इन", "उन", "एक", "कोई", "कुछ", "जो",
    "कि", "कर", "करना", "करता", "करती", "करते", "किया", "गया", "गई", "गए", "रहा",
    "रही", "रहे", "लिए", "साथ", "बाद", "पहले", "आप", "हम", "तुम", "मैं", "मेरा",
    "मेरी", "मेरे", "अपना", "अपनी", "अपने", "वाला", "वाली", "वाले", "सकता", "सकती",
}

ALL_STOPWORDS = (STOPWORDS_EN | STOPWORDS_HINGLISH | STOPWORDS_HINDI) - NEGATION_WORDS

# Light common Hinglish spelling normalization (high-confidence only)
HINGLISH_NORM_MAP = {
    "nhi": "nahi",
    "nahin": "nahi",
    "nai": "nahi",
    "achha": "accha",
    "achcha": "accha",
    "acha": "accha",
    "bht": "bahut",
    "bhot": "bahut",
    "bohot": "bahut",
    "boht": "bahut",
    "bhut": "bahut",
    "mst": "mast",
    "bkwass": "bakwas",
    "bakwaas": "bakwas",
    "bkr": "bekar",
    "bekaar": "bekar",
    "thk": "theek",
    "thik": "theek",
    "nyce": "nice",
    "nyc": "nice",
    "gud": "good",
    "gd": "good",
    "plz": "please",
    "pls": "please",
    "krna": "karna",
    "kr": "kar",
    "h": "hai",
    "mza": "maza",
    "majja": "maza",
    "mjaa": "maza",
    "osm": "awesome",
    "awsome": "awesome",
    "awsm": "awesome",
}


def detect_script(text: str) -> str:
    """Classify text script into Devanagari, Roman, Mixed, or Other."""
    if not isinstance(text, str) or not text.strip():
        return "Other"
    dev_count = len(DEVANAGARI_RE.findall(text))
    lat_count = len(LATIN_RE.findall(text))
    if dev_count == 0 and lat_count == 0:
        return "Other"
    if dev_count > 0 and lat_count > 0:
        ratio = dev_count / (dev_count + lat_count)
        if 0.15 <= ratio <= 0.85:
            return "Mixed"
        return "Devanagari" if dev_count > lat_count else "Roman"
    return "Devanagari" if dev_count > 0 else "Roman"


def extract_emojis(text: str) -> list[str]:
    """Return list of emoji characters appearing in text."""
    if not isinstance(text, str):
        return []
    return EMOJI_RE.findall(text)


def tokenize_text(text: str) -> list[str]:
    """Whitespace & emoji-aware tokenization preserving Devanagari words."""
    if not isinstance(text, str) or not text.strip():
        return []
    # Add spaces around emojis so they stand as individual tokens
    spaced = EMOJI_RE.sub(lambda m: f" {m.group(0)} ", text)
    spaced = re.sub(r"([!?.,;:])", r" \1 ", spaced)
    return [tok for tok in spaced.split() if tok]


def clean_text(
    text: str,
    remove_stopwords: bool = False,
    normalize_hinglish: bool = True,
    keep_emojis: bool = True,
    lowercase: bool = True,
) -> str:
    """Clean a single Hindi/Hinglish/English text string."""
    if not isinstance(text, str):
        return ""

    # 1. Unicode NFC normalization (critical for Devanagari combining marks)
    s = unicodedata.normalize("NFC", text)
    # 2. Decode HTML entities and strip HTML tags
    s = html.unescape(s)
    s = HTML_TAG_RE.sub(" ", s)
    # 3. Remove URLs and @mentions; keep hashtag text
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(r" \1 ", s)
    # 4. Lowercase (does not affect Devanagari)
    if lowercase:
        s = s.lower()
    # 5. Strip unwanted punctuation while keeping !, ?, ', Devanagari, and emojis
    if keep_emojis:
        s = PUNCT_KEEP_RE.sub(" ", s)
        # Space out emojis so n-grams/word vectorizers treat them as distinct tokens
        s = EMOJI_RE.sub(lambda m: f" {m.group(0)} ", s)
    else:
        s = EMOJI_RE.sub(" ", s)
        s = re.sub(r"[^\w\s\u0900-\u097F!?']", " ", s, flags=re.UNICODE)
    # 6. Collapse repeated characters (>2 -> 2) e.g. 'bohooooot' -> 'bohoot'
    s = ELONGATED_CHAR_RE.sub(r"\1\1", s)
    # 7. Token-level normalization and optional stopword removal
    tokens = s.split()
    out_tokens: list[str] = []
    for tok in tokens:
        t = tok
        if normalize_hinglish and t in HINGLISH_NORM_MAP:
            t = HINGLISH_NORM_MAP[t]
        if remove_stopwords and t in ALL_STOPWORDS and t not in NEGATION_WORDS:
            continue
        out_tokens.append(t)

    cleaned = " ".join(out_tokens)
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_for_dedup(text: str) -> str:
    """Aggressive normalization solely for detecting near/exact duplicate texts."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFC", text).lower()
    s = URL_RE.sub("", s)
    s = MENTION_RE.sub("", s)
    s = re.sub(r"\s+", " ", re.sub(r"[^\w\u0900-\u097F\s]", "", s)).strip()
    return s


def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str = "original_text",
    label_col: str = "sentiment",
    remove_stopwords: bool = False,
    drop_duplicates: bool = True,
    keep_emojis: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean a dataframe, preserve original_text, and report exact cleaning stats."""
    stats = {"initial_rows": int(len(df))}
    out = df.copy()

    # Handle missing text or labels
    out = out.dropna(subset=[text_col, label_col]).copy()
    out[text_col] = out[text_col].astype(str)
    out = out[out[text_col].str.strip() != ""].copy()
    stats["after_missing_drop"] = int(len(out))

    # Standardize labels
    out[label_col] = out[label_col].astype(str).str.strip().str.capitalize()
    valid_labels = {"Positive", "Negative", "Neutral"}
    out = out[out[label_col].isin(valid_labels)].copy()
    stats["after_label_filter"] = int(len(out))

    # Clean text while keeping original_text intact
    out["cleaned_text"] = out[text_col].apply(
        lambda t: clean_text(t, remove_stopwords=remove_stopwords, keep_emojis=keep_emojis)
    )
    out["dedup_key"] = out[text_col].apply(normalize_for_dedup)
    out["script"] = out[text_col].apply(detect_script)
    out["char_len"] = out[text_col].str.len()
    out["word_len"] = out["cleaned_text"].apply(lambda t: len(t.split()) if t else 0)
    out["emoji_count"] = out[text_col].apply(lambda t: len(extract_emojis(t)))

    # Remove empty cleaned rows (e.g., URL-only comments)
    out = out[(out["cleaned_text"].str.strip() != "") & (out["dedup_key"] != "")].copy()
    stats["after_empty_cleaned_drop"] = int(len(out))

    # Remove exact and normalized duplicates
    if drop_duplicates:
        before_dup = len(out)
        # Flag conflicting labels on identical normalized text first
        label_nunique = out.groupby("dedup_key")[label_col].nunique()
        conflicting_keys = set(label_nunique[label_nunique > 1].index)
        stats["conflicting_label_keys"] = int(len(conflicting_keys))
        if conflicting_keys:
            out = out[~out["dedup_key"].isin(conflicting_keys)].copy()
        out = out.drop_duplicates(subset=["dedup_key"], keep="first").copy()
        stats["duplicates_removed"] = int(before_dup - len(out))
    else:
        stats["conflicting_label_keys"] = 0
        stats["duplicates_removed"] = 0

    out = out.reset_index(drop=True)
    stats["final_rows"] = int(len(out))
    return out, stats


def batch_clean_texts(texts: Iterable[str], **kwargs) -> list[str]:
    return [clean_text(t, **kwargs) for t in texts]
