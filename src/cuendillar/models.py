"""Core models, time parsing, text normalization, and cue/negation helpers (pure Python stdlib)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.25
SUMMARY_MAX_LEN = 220
MAX_CONTENT_CHARS = 32_768

_CUE_RE = re.compile(
    r"husker du|husket du|minnes du|for en stund siden|for lenge siden|for (?:en )?(?:måned|uke|time)s? siden|"
    r"for (?:et|ett) (?:halvt )?år siden|for \w+ (?:måneder|uker|år|dager) siden|sist (?:vi|jeg|du)|forrige gang|"
    r"tidligere|i fjor|i vår|i høst|i sommer|snakket vi om|fortalte (?:jeg|du)|sa (?:jeg|du) (?:til deg )?(?:at|noe)|"
    r"do you remember|remember when|a while ago|long time ago|last time we|months? ago|years? ago|weeks? ago|"
    r"back when|previously|earlier we|we (?:talked|discussed|spoke) about|i told you|you told me",
    re.IGNORECASE,
)

_SCAFFOLD_RE = re.compile(
    r"\b(?:husker du|husket du|minnes du|hva sa (?:jeg|du)(?: til deg)? om|hva skjedde med|hvordan vi fikset|"
    r"hvordan vi|noe som er skjedd|snakket vi om(?: angående)?|det vi bestemte om|forrige gang vi snakket om|"
    r"do you remember|remember when|when did we|what happened (?:to|with)|what did i say about|"
    r"for (?:en stund|lenge|et halvt år|ett halvt år|et års tid|\w+ (?:måneder|måned|uker|uke|år|dager|dag)) siden|"
    r"(?:two|three|four|five|six|a|one|\d+) (?:months?|years?|weeks?|days?) ago|"
    r"i fjor|før sommeren|i sommer|i høst|i vår|i vinter|tidligere i år|tidligere|previously|a while ago|long time ago)\b",
    re.IGNORECASE,
)

_TEMPORAL_HINTS: list[tuple[re.Pattern[str], float, float]] = [
    (re.compile(r"\b(?:for (?:et|ett) halvt år siden|half a year ago|6 months? ago)\b", re.I), 182.0, 90.0),
    (re.compile(r"\b(?:for (?:to|2) år siden|two years? ago|2 years? ago)\b", re.I), 730.0, 180.0),
    (re.compile(r"\b(?:i fjor|for (?:et|ett) års? (?:tid )?siden|a year ago|last year)\b", re.I), 365.0, 150.0),
    (re.compile(r"\bfor (\d+) måneder? siden|(\d+) months? ago\b", re.I), -30.0, 45.0),
    (re.compile(r"\bfor (\d+) år siden|(\d+) years? ago\b", re.I), -365.0, 150.0),
    (re.compile(r"\b(?:for lenge siden|long time ago)\b", re.I), 450.0, 300.0),
]

_FACT_TOKEN_RE = re.compile(
    r"(?i:https?://\S+|\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b"
    r"|\b[a-zæøå]+[-_/]\d+[a-zæøå0-9_-]*\b"
    r"|\b\d+(?:[.:/-]\d+)*\b)"
    r"|(?<!\w)/[A-Za-z0-9._/-]+"
    r"|\b[A-ZÆØÅ]{2,}[A-ZÆØÅ0-9_-]*\b"
)

_NEGATION_RE = re.compile(
    r"\b(?:ikke|aldri|ingen|ingenting|uten|verken|nei|not|never|no|none|neither|without|don't|doesn't|didn't|won't|can't|cannot|isn't|aren't|wasn't|weren't)\b",
    re.IGNORECASE,
)

STOPWORDS: frozenset[str] = frozenset({
    # Norwegian
    "og", "i", "jeg", "det", "at", "en", "et", "den", "til", "er", "som", "på", "de", "med", "han", "av",
    "ikke", "der", "så", "var", "meg", "seg", "men", "ett", "har", "om", "vi", "min", "mitt", "ha", "hadde",
    "hun", "nå", "over", "da", "ved", "fra", "du", "ut", "sin", "dem", "oss", "opp", "man", "kan", "hans",
    "hvor", "eller", "hva", "skal", "selv", "sjøl", "her", "alle", "vil", "bli", "ble", "blitt", "kunne",
    "inn", "når", "være", "kom", "noen", "noe", "ville", "dere", "som", "deres", "kun", "ja", "etter", "ned",
    "skulle", "denne", "for", "deg", "si", "sine", "sitt", "mot", "å", "meget", "hvorfor", "dette", "disse",
    "uten", "hvordan", "ingen", "din", "ditt", "blir", "samme", "hvilken", "hvilke", "sånn", "inni", "mellom",
    "vår", "hver", "hvem", "vors", "hvis", "både", "bare", "enn", "fordi", "før", "mange", "også", "slik",
    "vært", "være", "båe", "begge", "siden", "dykk", "dykkar", "dei", "deira", "deires", "deim", "di", "då",
    "eg", "ein", "eit", "eitt", "elles", "honom", "hjå", "ho", "hoe", "henne", "hennar", "hennes", "hoss",
    "hossen", "ikkje", "ingi", "inkje", "korleis", "korso", "kva", "kvar", "kvarhelst", "kven", "kvi",
    "kvifor", "me", "medan", "mi", "mine", "mykje", "no", "nokon", "noka", "nokor", "noko", "nokre", "si",
    "sia", "sidan", "so", "somt", "somme", "um", "upp", "vere", "vore", "verte", "vort", "varte", "vart",
    "husker", "husket", "minnes", "stund", "lenge", "gangen", "gang", "forrige", "tidligere", "fjor",
    "år", "året", "årene", "halvt", "halvannet", "måned", "måneder", "uke", "uker", "dag", "dager",
    "fikset", "skjedde", "kommer", "heter",
    # English
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "it", "for", "not", "on", "with", "he",
    "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she", "or",
    "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up", "out", "if", "about",
    "who", "get", "which", "go", "me", "when", "make", "can", "like", "time", "just", "him", "know", "take",
    "into", "your", "some", "could", "them", "see", "other", "than", "then", "now", "look", "only", "come",
    "its", "over", "think", "also", "back", "after", "use", "two", "how", "our", "first", "well", "way",
    "even", "new", "want", "because", "any", "these", "give", "day", "most", "us", "was", "were", "been",
    "has", "had", "did", "does", "are", "is", "remember", "ago", "while", "months", "month", "years", "year",
})


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_to_ts(value: str) -> float:
    s = (value or "").strip()
    if not s:
        raise ValueError("empty timestamp")
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def ts_to_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_hash(content: str) -> str:
    return hashlib.sha256(" ".join((content or "").strip().lower().split()).encode("utf-8")).hexdigest()


def make_summary(content: str, summary: Optional[str] = None, max_len: int = SUMMARY_MAX_LEN) -> str:
    text = " ".join((summary or content or "").split())
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 1]
    if " " in cut[max_len // 2 :]:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,.;:") + "…"


def is_memory_cue(query: str) -> bool:
    return bool(_CUE_RE.search(query or ""))


def clean_query_text(query: str) -> str:
    stripped = _SCAFFOLD_RE.sub(" ", query or "")
    cleaned = " ".join(re.sub(r"[?!.,;:()\"']+", " ", stripped).split())
    cleaned = re.sub(r"^(?:med|om|angående|på|til|for|about|with|on|regarding)\s+", "", cleaned, flags=re.I)
    return cleaned if cleaned else (query or "").strip()


def extract_temporal_hint(query: str) -> Optional[tuple[float, float]]:
    for pat, unit, sigma in _TEMPORAL_HINTS:
        m = pat.search(query or "")
        if m:
            if unit < 0:
                nums = [g for g in m.groups() if g is not None]
                if nums:
                    return (int(nums[0]) * abs(unit), sigma)
            else:
                return (unit, sigma)
    return None


def factual_fingerprint(text: str) -> frozenset[str]:
    return frozenset(m.group(0).lower() for m in _FACT_TOKEN_RE.finditer(text or ""))


def negation_count(text: str) -> int:
    return len(_NEGATION_RE.findall(text or ""))


def extract_fts_tokens(text: str) -> list[str]:
    raw = re.findall(r"[A-Za-zÆØÅæøå0-9][A-Za-zÆØÅæøå0-9_-]*", text or "")
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        low = tok.lower()
        if len(low) < 2 or low in STOPWORDS:
            continue
        if low not in seen:
            seen.add(low)
            out.append(low)
    return out


def light_stem(word: str) -> str:
    """Light Norwegian/English inflection stemmer for FTS5 query expansion (garasjen -> garasje)."""
    w = (word or "").lower()
    for suf in ("ene", "ane", "het", "ing", "en", "et", "er", "es", "ed", "n", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            cand = w[: -len(suf)]
            # Preserve root 'e' for Norwegian -en nouns when stripping just 'n' gives a cleaner stem (garasjen -> garasje)
            if suf == "en" and len(w) >= 6 and w.endswith("en"):
                return w[:-1]
            return cand
    return w


@dataclass
class MemoryRecord:
    id: str
    content: str
    summary: str
    category: str = "general"
    tags: list[str] = field(default_factory=list)
    session_id: str = ""
    created_at: str = ""
    created_ts: float = 0.0
    updated_at: str = ""
    status: str = "active"
    content_hash: str = ""
    vector_slot: int = -1
    synced: int = 0

    def to_public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "date": self.created_at[:10] if self.created_at else "",
            "created_at": self.created_at,
            "category": self.category,
            "tags": list(self.tags),
            "summary": self.summary,
            "content": self.content,
            "status": self.status,
        }


@dataclass
class RecallHit:
    record: MemoryRecord
    score: float
    source: str
    semantic_score: float = 0.0
    fts_score: float = 0.0
