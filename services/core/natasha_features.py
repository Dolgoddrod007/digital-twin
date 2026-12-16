"""Best-effort linguistic hints; not a safety or clinical classifier."""
from dataclasses import dataclass
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)
MAX_TEXT_CHARS = 2000
MAX_TOKENS = 80


@dataclass(frozen=True)
class NatashaFeatures:
    lemmas: tuple[str, ...]
    negated_lemmas: tuple[str, ...]
    truncated: bool = False
    nouns: tuple[str, ...] = ()


@lru_cache(maxsize=1)
def _pipeline():
    from natasha import Segmenter, NewsEmbedding, NewsMorphTagger, NewsSyntaxParser, MorphVocab
    embeddings = NewsEmbedding()
    return Segmenter(), NewsMorphTagger(embeddings), NewsSyntaxParser(embeddings), MorphVocab()


@lru_cache(maxsize=1)
def _optional_vocabulary():
    try:
        return _pipeline()[3]
    except Exception as error:
        logger.warning("Natasha vocabulary unavailable (error_type=%s)", type(error).__name__)
        return None


def known_word_lemma(word: str) -> str | None:
    """Extra retrieval hint for dictionary words, not spelling correction."""
    vocabulary = _optional_vocabulary()
    if vocabulary is None:
        return None
    try:
        if not vocabulary.word_is_known(word):
            return None
        parses = vocabulary.parse(word)
        return parses[0].normal_form if parses else None
    except Exception:
        return None


def first_person_nouns(text: str) -> tuple[str, ...]:
    """Approximate nouns attributed to first-person grammatical subjects."""
    if not text.strip():
        return ()
    try:
        from natasha import Doc
        segmenter, tagger, parser, vocabulary = _pipeline()
        doc = Doc(text[:MAX_TEXT_CHARS])
        doc.segment(segmenter)
        doc.tag_morph(tagger)
        doc.parse_syntax(parser)
        tokens = doc.tokens[:MAX_TOKENS]
        by_id = {token.id: token for token in tokens}
        claims = []
        for token in tokens:
            if token.text.casefold() != "я" or token.rel not in {"nsubj", "nsubj:pass"}:
                continue
            head = by_id.get(token.head_id)
            if head and head.pos in {"NOUN", "PROPN"}:
                head.lemmatize(vocabulary)
                if head.lemma:
                    claims.append(head.lemma)
        return tuple(claims)
    except Exception as error:
        logger.warning("Natasha role analysis unavailable (error_type=%s)", type(error).__name__)
        return ()


def is_known_proper_name(word: str) -> bool:
    vocabulary = _optional_vocabulary()
    if vocabulary is None:
        return False
    try:
        parses = vocabulary.parse(word)
        return bool(parses and vocabulary.word_is_known(word) and
                    parses[0].tag.grammemes.intersection({"Name", "Surn", "Patr", "Geox"}))
    except Exception:
        return False


def extract_natasha_features(text: str) -> NatashaFeatures | None:
    """Return bounded hints or None on failure; never alter the source text.

    Dependency parses are approximate, especially for typos and colloquial text.
    Negation detection is a hint, not a conclusion about a person's state.
    """
    if not text.strip():
        return NatashaFeatures((), ())
    try:
        from natasha import Doc
        segmenter, tagger, parser, vocabulary = _pipeline()
        truncated = len(text) > MAX_TEXT_CHARS
        doc = Doc(text[:MAX_TEXT_CHARS])
        doc.segment(segmenter)
        doc.tag_morph(tagger)
        doc.parse_syntax(parser)
        tokens = doc.tokens[:MAX_TOKENS]
        truncated = truncated or len(doc.tokens) > MAX_TOKENS
        for token in tokens:
            token.lemmatize(vocabulary)
        by_id = {token.id: token for token in tokens}
        lemmas = tuple(token.lemma for token in tokens if token.lemma and token.pos != "PUNCT")
        negated = []
        for index, token in enumerate(tokens):
            if token.text.casefold() != "не":
                continue
            # "Не только" does not negate the associated word.
            if index + 1 < len(tokens) and tokens[index + 1].text.casefold() == "только":
                continue
            head = by_id.get(token.head_id)
            if head and head.lemma and head.pos in {"VERB", "AUX", "ADJ", "ADV"}:
                negated.append(head.lemma)
        nouns = tuple(token.lemma for token in tokens if token.lemma and token.pos in {"NOUN", "PROPN"})
        return NatashaFeatures(lemmas, tuple(negated), truncated, nouns)
    except Exception as error:
        logger.warning("Natasha analysis unavailable (error_type=%s)", type(error).__name__)
        return None
