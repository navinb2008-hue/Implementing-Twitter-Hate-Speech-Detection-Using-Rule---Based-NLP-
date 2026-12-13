"""Rule-based NLP preprocessing and hate-speech classification engine."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

LOCAL_NLTK_DIR = Path(__file__).resolve().parent / "nltk_data"
if LOCAL_NLTK_DIR.exists():
    nltk.data.path.insert(0, str(LOCAL_NLTK_DIR))


def ensure_nltk_resources() -> None:
    """Ensure required NLTK corpora are available locally."""
    required = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for path, package in required:
        try:
            nltk.data.find(path)
        except LookupError:
            LOCAL_NLTK_DIR.mkdir(parents=True, exist_ok=True)
            nltk.download(package, download_dir=str(LOCAL_NLTK_DIR), quiet=True)
            if str(LOCAL_NLTK_DIR) not in nltk.data.path:
                nltk.data.path.insert(0, str(LOCAL_NLTK_DIR))


ensure_nltk_resources()


# Separate keyword dictionaries per category (Module 4 requirement)
# Words are stored in base/lowercase form; stemmed variants are also generated
# using PorterStemmer so inflected forms (e.g., "hating", "idiots") match reliably.
HATE_SPEECH_KEYWORDS: Dict[str, float] = {
    "subhuman": 4.5,
    "vermin": 4.5,
    "parasite": 4.0,
    "infest": 4.0,
    "infestation": 4.0,
    "exterminate": 5.0,
    "genocide": 5.0,
    "supremacy": 4.5,
    "supremacist": 4.5,
    "deport": 3.5,
    "banish": 3.5,
    "expel": 3.5,
    "inferior": 3.5,
    "bigot": 3.0,
    "bigotry": 3.0,
    "racist": 3.5,
    "racism": 3.0,
    "xenophobe": 4.0,
    "xenophobia": 3.5,
    "homophobe": 4.0,
    "homophobic": 4.0,
    "islamophobe": 4.0,
    "antisemitic": 4.5,
    "lynch": 5.0,
    "slaughter": 4.5,
    "scum": 3.5,
    "pest": 3.5,
    "plague": 3.0,
    "savages": 4.0,
    "savage": 3.0,
    "filth": 3.5,
    "invader": 3.5,
    "invaders": 3.5,
    "segregate": 4.0,
    "hatred": 3.0,
    "hateful": 3.0,
    "nazi": 4.5,
    "fascist": 3.5,
    "breed": 2.5,
    "dehumanize": 4.0,
}

OFFENSIVE_KEYWORDS: Dict[str, float] = {
    "idiot": 2.5,
    "stupid": 2.0,
    "moron": 2.5,
    "dumb": 2.0,
    "dumbass": 3.0,
    "fool": 2.0,
    "loser": 2.5,
    "pathetic": 2.5,
    "trash": 2.0,
    "garbage": 2.0,
    "jerk": 2.5,
    "suck": 2.0,
    "sucks": 2.0,
    "crap": 2.0,
    "hell": 1.5,
    "damn": 1.5,
    "asshole": 3.0,
    "bitch": 3.0,
    "bastard": 3.0,
    "shit": 2.5,
    "bullshit": 2.5,
    "fuck": 3.0,
    "fucking": 3.0,
    "clown": 2.0,
    "brainless": 2.5,
    "worthless": 2.5,
    "disgusting": 2.0,
    "toxic": 2.0,
    "annoying": 1.5,
    "lame": 1.5,
    "creep": 2.5,
    "freak": 2.5,
    "coward": 2.0,
    "liar": 1.5,
    "ridiculous": 1.5,
    "useless": 2.0,
    "ignorant": 2.0,
    "shutup": 2.5,
    "nonsense": 1.5,
}

NEUTRAL_KEYWORDS: Dict[str, float] = {
    "happy": 1.5,
    "great": 1.5,
    "good": 1.5,
    "love": 1.5,
    "respect": 2.0,
    "peace": 2.0,
    "community": 1.5,
    "support": 1.5,
    "thank": 1.5,
    "thanks": 1.5,
    "welcome": 1.5,
    "awesome": 1.5,
    "wonderful": 1.5,
    "learn": 1.5,
    "learning": 1.5,
    "hope": 1.5,
    "kind": 1.5,
    "kindness": 2.0,
    "friend": 1.5,
    "help": 1.5,
    "together": 1.5,
    "celebrate": 1.5,
    "progress": 1.5,
    "fair": 1.5,
    "equality": 2.0,
    "update": 1.0,
    "morning": 1.0,
    "coffee": 1.0,
    "project": 1.0,
    "conference": 1.0,
    "research": 1.0,
    "weather": 1.0,
    "release": 1.0,
    "unity": 2.0,
    "inclusive": 2.0,
    "diversity": 2.0,
}


@dataclass(frozen=True)
class PatternRule:
    name: str
    category: str
    regex: re.Pattern
    weight: float
    severity: str


# Linguistic pattern rules evaluated on URL-free lowercase text
PATTERN_RULES: List[PatternRule] = [
    # Severe Hate Speech Patterns (highest priority)
    PatternRule(
        name="Group-Directed Violence / Harm",
        category="Hate Speech",
        regex=re.compile(
            r"\b(kill|eliminate|exterminate|wipe out|destroy|attack|burn|eradicate)\s+"
            r"(all|every|those|these|the)\s+[a-z]+\b"
        ),
        weight=7.0,
        severity="severe",
    ),
    PatternRule(
        name="Group Dehumanization",
        category="Hate Speech",
        regex=re.compile(
            r"\b(these|those|all|such)\s+[a-z]+\s+(are|look like|act like)\s+"
            r"(vermin|animals|rats|parasites|cancer|subhuman|scum|plague|disease|trash|pests)\b"
        ),
        weight=6.5,
        severity="severe",
    ),
    PatternRule(
        name="Expulsion / Exclusion Rhetoric",
        category="Hate Speech",
        regex=re.compile(
            r"\b(go back to (your|their) country|don'?t belong here|kick (them|all [a-z]+) out|"
            r"ban all [a-z]+|deport (all|every|them)|get rid of all [a-z]+)\b"
        ),
        weight=6.5,
        severity="severe",
    ),
    PatternRule(
        name="Explicit Group Hatred",
        category="Hate Speech",
        regex=re.compile(
            r"\b(i hate|we hate|hate all|despise all)\s+"
            r"(immigrants|refugees|muslims|christians|jews|hindus|blacks|whites|asians|"
            r"gays|lesbians|trans|women|men|foreigners|minorities|people from)\b"
        ),
        weight=6.5,
        severity="severe",
    ),
    PatternRule(
        name="Supremacy / Inferiority Claim",
        category="Hate Speech",
        regex=re.compile(
            r"\b(inferior (race|group|people|breed)|superior (race|blood|people)|"
            r"your kind (should not|shouldn'?t|do not|don'?t) deserve|ethnic cleansing|"
            r"no rights for [a-z]+)\b"
        ),
        weight=6.5,
        severity="severe",
    ),
    PatternRule(
        name="Targeted Slur / Group Generalization",
        category="Hate Speech",
        regex=re.compile(
            r"\b(all|every)\s+(immigrants|refugees|muslims|christians|jews|blacks|whites|"
            r"asians|gays|women|men|foreigners|minorities)\s+"
            r"(are|must be)\s+(criminals|terrorists|evil|dangerous|inferior|parasites|scum|banned|deported)\b"
        ),
        weight=6.5,
        severity="severe",
    ),
    # Offensive Language Patterns
    PatternRule(
        name="Direct Personal Insult",
        category="Offensive Language",
        regex=re.compile(
            r"\b(you are|you'?re|ur|he is|she is|they are)\s+(such\s+)?(an?\s+)?"
            r"(idiot|moron|stupid|loser|pathetic|clown|jerk|freak|dumb|dumbass|worthless|trash|fool)\b"
        ),
        weight=4.0,
        severity="moderate",
    ),
    PatternRule(
        name="Aggressive Dismissal / Hostility",
        category="Offensive Language",
        regex=re.compile(
            r"\b(shut the hell up|shut up|go to hell|get lost|piece of (trash|shit|garbage|crap)|"
            r"nobody cares about you|waste of space)\b"
        ),
        weight=4.0,
        severity="moderate",
    ),
    PatternRule(
        name="Profane / Vulgar Expression",
        category="Offensive Language",
        regex=re.compile(
            r"\b(what the hell|this is bullshit|you suck|screw you|piss off|wtf|stfu)\b"
        ),
        weight=3.5,
        severity="moderate",
    ),
]

COUNTER_SPEECH_PATTERN = re.compile(
    r"\b(stop|against|fight|end|condemn|oppose|combat|reject|stand against|no place for)\s+"
    r"(hate|hate speech|hatred|racism|bigotry|xenophobia|discrimination|prejudice|abuse)\b"
)


@dataclass
class PreprocessingResult:
    original_text: str
    lowercased_text: str
    url_removed_text: str
    cleaned_text: str
    raw_tokens: List[str]
    removed_stopwords: List[str]
    filtered_tokens: List[str]
    stemmed_tokens: List[str]
    preprocessed_text: str


class RuleBasedHateSpeechEngine:
    """NLTK preprocessing pipeline combined with rule-based NLP classification."""

    URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+|t\.co/\S+)", re.IGNORECASE)
    MENTION_PATTERN = re.compile(r"@\w+")
    SPECIAL_CHARS_PATTERN = re.compile(r"[^a-z\s]")
    MULTI_SPACE_PATTERN = re.compile(r"\s+")

    def __init__(self) -> None:
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words("english"))
        # Build stemmed lookup dictionaries alongside exact lowercase dictionaries
        self.hate_stems = self._build_stem_map(HATE_SPEECH_KEYWORDS)
        self.offensive_stems = self._build_stem_map(OFFENSIVE_KEYWORDS)
        self.neutral_stems = self._build_stem_map(NEUTRAL_KEYWORDS)

    def _build_stem_map(self, keywords: Dict[str, float]) -> Dict[str, Tuple[str, float]]:
        stem_map: Dict[str, Tuple[str, float]] = {}
        for word, weight in keywords.items():
            stemmed = self.stemmer.stem(word)
            # Keep the higher weight if two words share a stem
            if stemmed not in stem_map or weight > stem_map[stemmed][1]:
                stem_map[stemmed] = (word, weight)
        return stem_map

    def preprocess(self, text: str) -> PreprocessingResult:
        """Run full NLTK preprocessing pipeline on input text."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text cannot be empty. Please enter a Twitter-style message to analyze.")

        original_text = text.strip()
        lowercased_text = original_text.lower()

        # Remove URLs first; keep readable words from hashtags by stripping '#' later
        url_removed_text = self.URL_PATTERN.sub(" ", lowercased_text)
        # Remove @handles so usernames do not falsely trigger keywords
        no_mentions = self.MENTION_PATTERN.sub(" ", url_removed_text)
        # Remove RT retweet marker at beginning
        no_rt = re.sub(r"\brt\b", " ", no_mentions)
        # Keep apostrophe-joined text readable for pattern checks, then clean special chars
        pattern_ready_text = self.MULTI_SPACE_PATTERN.sub(" ", no_rt).strip()

        cleaned_text = self.SPECIAL_CHARS_PATTERN.sub(" ", pattern_ready_text)
        cleaned_text = self.MULTI_SPACE_PATTERN.sub(" ", cleaned_text).strip()

        if not cleaned_text:
            raise ValueError(
                "Invalid text: no analyzable alphabetic words remain after removing URLs, @mentions, and special characters."
            )

        raw_tokens = word_tokenize(cleaned_text)
        # Keep only alphabetic tokens
        raw_tokens = [tok for tok in raw_tokens if tok.isalpha()]

        if not raw_tokens:
            raise ValueError(
                "Invalid text: no valid word tokens could be extracted from the message."
            )

        removed_stopwords = [tok for tok in raw_tokens if tok in self.stop_words]
        filtered_tokens = [tok for tok in raw_tokens if tok not in self.stop_words]

        # If all tokens were stopwords (e.g., "this is it"), retain raw tokens for display clarity
        tokens_for_stemming = filtered_tokens if filtered_tokens else raw_tokens
        stemmed_tokens = [self.stemmer.stem(tok) for tok in tokens_for_stemming]
        preprocessed_text = " ".join(stemmed_tokens)

        return PreprocessingResult(
            original_text=original_text,
            lowercased_text=lowercased_text,
            url_removed_text=pattern_ready_text,
            cleaned_text=cleaned_text,
            raw_tokens=raw_tokens,
            removed_stopwords=removed_stopwords,
            filtered_tokens=filtered_tokens,
            stemmed_tokens=stemmed_tokens,
            preprocessed_text=preprocessed_text,
        )

    def _match_dictionary(
        self,
        filtered_tokens: List[str],
        stemmed_tokens: List[str],
        exact_dict: Dict[str, float],
        stem_map: Dict[str, Tuple[str, float]],
    ) -> Tuple[float, List[dict]]:
        """Score keyword frequencies using exact tokens and Porter-stemmed matches."""
        total_score = 0.0
        matched: Dict[str, dict] = {}

        token_pairs = list(zip(filtered_tokens, stemmed_tokens))
        for raw_tok, stem_tok in token_pairs:
            matched_key = None
            weight = 0.0

            if raw_tok in exact_dict:
                matched_key = raw_tok
                weight = exact_dict[raw_tok]
            elif stem_tok in stem_map:
                matched_key, weight = stem_map[stem_tok]

            if matched_key is not None:
                total_score += weight
                if matched_key not in matched:
                    matched[matched_key] = {
                        "keyword": matched_key,
                        "token": raw_tok,
                        "stem": stem_tok,
                        "count": 0,
                        "weight": weight,
                        "total_weight": 0.0,
                    }
                matched[matched_key]["count"] += 1
                matched[matched_key]["total_weight"] = round(
                    matched[matched_key]["total_weight"] + weight, 2
                )

        return round(total_score, 2), list(matched.values())

    def analyze(self, text: str) -> dict:
        """Preprocess and classify text into Hate Speech, Offensive Language, or Neutral."""
        prep = self.preprocess(text)

        # Match separate keyword dictionaries using filtered + stemmed tokens
        tokens_to_score = prep.filtered_tokens if prep.filtered_tokens else prep.raw_tokens
        hate_kw_score, hate_matches = self._match_dictionary(
            tokens_to_score, prep.stemmed_tokens, HATE_SPEECH_KEYWORDS, self.hate_stems
        )
        off_kw_score, off_matches = self._match_dictionary(
            tokens_to_score, prep.stemmed_tokens, OFFENSIVE_KEYWORDS, self.offensive_stems
        )
        neu_kw_score, neu_matches = self._match_dictionary(
            tokens_to_score, prep.stemmed_tokens, NEUTRAL_KEYWORDS, self.neutral_stems
        )

        # Evaluate linguistic patterns against URL/mention-cleaned lowercase text
        matched_patterns: List[dict] = []
        hate_pattern_score = 0.0
        off_pattern_score = 0.0
        has_severe_hate_pattern = False

        for rule in PATTERN_RULES:
            found = rule.regex.search(prep.url_removed_text)
            if found:
                matched_patterns.append(
                    {
                        "name": rule.name,
                        "category": rule.category,
                        "matched_text": found.group(0),
                        "weight": rule.weight,
                        "severity": rule.severity,
                    }
                )
                if rule.category == "Hate Speech":
                    hate_pattern_score += rule.weight
                    if rule.severity == "severe":
                        has_severe_hate_pattern = True
                elif rule.category == "Offensive Language":
                    off_pattern_score += rule.weight

        # Counter-speech / anti-hate context mitigation (when no severe hate pattern matched)
        counter_speech_match = COUNTER_SPEECH_PATTERN.search(prep.url_removed_text)
        counter_speech_applied = False
        if counter_speech_match and not has_severe_hate_pattern:
            counter_speech_applied = True
            hate_kw_score = round(max(0.0, hate_kw_score * 0.2), 2)
            neu_kw_score = round(neu_kw_score + 4.0, 2)
            matched_patterns.append(
                {
                    "name": "Anti-Hate / Counter-Speech Context",
                    "category": "Neutral",
                    "matched_text": counter_speech_match.group(0),
                    "weight": 4.0,
                    "severity": "mitigation",
                }
            )

        hate_score = round(hate_kw_score + hate_pattern_score, 2)
        offensive_score = round(off_kw_score + off_pattern_score, 2)
        neutral_score = round(neu_kw_score, 2)

        # Priority-based rule classification:
        # 1. Severe hate-related patterns or strong hate keyword score take top priority.
        # 2. Offensive language rules/keywords come second.
        # 3. Otherwise Neutral.
        if has_severe_hate_pattern or (hate_score >= 3.5 and hate_score >= offensive_score * 0.85):
            category = "Hate Speech"
        elif offensive_score >= 2.0 or (offensive_score > 0 and offensive_score > neutral_score):
            category = "Offensive Language"
        elif hate_score >= 3.0:
            category = "Hate Speech"
        else:
            category = "Neutral"
            if neutral_score == 0 and hate_score == 0 and offensive_score == 0:
                neutral_score = 1.0  # Baseline neutral score for clean everyday messages

        total_score = hate_score + offensive_score + neutral_score
        if total_score > 0:
            active_score = {
                "Hate Speech": hate_score,
                "Offensive Language": offensive_score,
                "Neutral": neutral_score,
            }[category]
            confidence = round((active_score / total_score) * 100, 1)
        else:
            confidence = 100.0

        reason = self._build_reason(
            category=category,
            hate_score=hate_score,
            offensive_score=offensive_score,
            neutral_score=neutral_score,
            has_severe_hate_pattern=has_severe_hate_pattern,
            counter_speech_applied=counter_speech_applied,
            hate_matches=hate_matches,
            off_matches=off_matches,
            neu_matches=neu_matches,
            matched_patterns=matched_patterns,
        )

        # Flatten detected keywords for concise display while keeping per-category detail
        all_detected = []
        for item in hate_matches:
            all_detected.append({**item, "category": "Hate Speech"})
        for item in off_matches:
            all_detected.append({**item, "category": "Offensive Language"})
        for item in neu_matches:
            all_detected.append({**item, "category": "Neutral"})

        return {
            "original_text": prep.original_text,
            "preprocessing": asdict(prep),
            "category": category,
            "confidence": confidence,
            "scores": {
                "hate_speech": hate_score,
                "offensive_language": offensive_score,
                "neutral": neutral_score,
            },
            "detected_keywords": all_detected,
            "keywords_by_category": {
                "Hate Speech": hate_matches,
                "Offensive Language": off_matches,
                "Neutral": neu_matches,
            },
            "matched_patterns": matched_patterns,
            "priority_triggered": has_severe_hate_pattern,
            "reason": reason,
        }

    def _build_reason(
        self,
        category: str,
        hate_score: float,
        offensive_score: float,
        neutral_score: float,
        has_severe_hate_pattern: bool,
        counter_speech_applied: bool,
        hate_matches: List[dict],
        off_matches: List[dict],
        neu_matches: List[dict],
        matched_patterns: List[dict],
    ) -> str:
        parts: List[str] = []

        if category == "Hate Speech":
            if has_severe_hate_pattern:
                hate_pats = [p["name"] for p in matched_patterns if p["category"] == "Hate Speech"]
                parts.append(
                    f"Severe hate-speech pattern priority triggered ({', '.join(hate_pats)})."
                )
            if hate_matches:
                kw_list = ", ".join(f"{m['keyword']} (x{m['count']})" for m in hate_matches)
                parts.append(f"Matched hate-speech dictionary keywords: {kw_list}.")
            parts.append(
                f"Rule scores — Hate: {hate_score}, Offensive: {offensive_score}, Neutral: {neutral_score}."
            )
        elif category == "Offensive Language":
            off_pats = [p["name"] for p in matched_patterns if p["category"] == "Offensive Language"]
            if off_pats:
                parts.append(f"Matched offensive linguistic pattern(s): {', '.join(off_pats)}.")
            if off_matches:
                kw_list = ", ".join(f"{m['keyword']} (x{m['count']})" for m in off_matches)
                parts.append(f"Matched offensive keywords: {kw_list}.")
            parts.append(
                "No severe group-targeted hate pattern was detected, so it is classified as Offensive Language "
                f"(Offensive: {offensive_score} vs Hate: {hate_score})."
            )
        else:
            if counter_speech_applied:
                parts.append(
                    "Detected anti-hate / counter-speech context opposing hatred or discrimination."
                )
            if neu_matches:
                kw_list = ", ".join(f"{m['keyword']} (x{m['count']})" for m in neu_matches)
                parts.append(f"Matched neutral/constructive keywords: {kw_list}.")
            if not parts:
                parts.append(
                    "No hate-speech patterns or offensive dictionary keywords exceeded classification thresholds."
                )
            parts.append(
                f"Rule scores — Neutral: {neutral_score}, Offensive: {offensive_score}, Hate: {hate_score}."
            )

        return " ".join(parts)

    def get_dictionary_summary(self) -> dict:
        """Return metadata about dictionaries and rule counts for the About / UI views."""
        return {
            "hate_keywords_count": len(HATE_SPEECH_KEYWORDS),
            "offensive_keywords_count": len(OFFENSIVE_KEYWORDS),
            "neutral_keywords_count": len(NEUTRAL_KEYWORDS),
            "pattern_rules_count": len(PATTERN_RULES),
            "hate_keywords_sample": sorted(list(HATE_SPEECH_KEYWORDS.keys()))[:15],
            "offensive_keywords_sample": sorted(list(OFFENSIVE_KEYWORDS.keys()))[:15],
            "neutral_keywords_sample": sorted(list(NEUTRAL_KEYWORDS.keys()))[:15],
        }
