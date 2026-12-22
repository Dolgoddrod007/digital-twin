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


def _grammar_document(text: str):
    """Best-effort parse of a bounded message; callers must handle uncertainty."""
    from natasha import Doc
    segmenter, tagger, parser, vocabulary = _pipeline()
    document = Doc(text[:MAX_TEXT_CHARS])
    document.segment(segmenter)
    document.tag_morph(tagger)
    document.parse_syntax(parser)
    for token in document.tokens[:MAX_TOKENS]:
        token.lemmatize(vocabulary)
    return document


def explicit_verb_genders(text: str, person: str) -> set[str]:
    """Gender of finite predicates explicitly linked to a first/second person subject.

    This is grammatical evidence only; quotations and ambiguous parses are ignored.
    """
    if not text.strip() or any(mark in text for mark in ('«', '»', '“', '”', '"')):
        return set()
    pronoun = {"first": "я", "second": "ты"}.get(person)
    if not pronoun:
        return set()
    import re
    if not re.search(rf"\b{pronoun}\b", text, re.IGNORECASE):
        return set()
    try:
        doc = _grammar_document(text)
        tokens = doc.tokens[:MAX_TOKENS]
        by_id = {token.id: token for token in tokens}
        genders = set()
        for token in tokens:
            if token.text.casefold() != pronoun or token.rel not in {"nsubj", "nsubj:pass"}:
                continue
            head = by_id.get(token.head_id)
            if not head:
                continue
            predicates = [head] + [item for item in tokens if item.head_id == head.id and item.rel == "cop"]
            for predicate in predicates:
                if predicate.pos not in {"VERB", "AUX"}:
                    continue
                gender = predicate.feats.get("Gender")
                if gender in {"Masc", "Fem"} and predicate.feats.get("Number") == "Sing":
                    genders.add(gender)
        return genders
    except Exception as error:
        logger.warning("Grammatical agreement unavailable (error_type=%s)", type(error).__name__)
        return set()


def respondent_grammatical_gender(description: str) -> str | None:
    """Read an explicit singular role only; do not infer gender from names."""
    if not description.strip():
        return None
    try:
        doc = _grammar_document(description.split(",", 1)[0].split(";", 1)[0])
        vocabulary = _optional_vocabulary()
        for token in doc.tokens[:MAX_TOKENS]:
            if token.pos != "NOUN" or token.feats.get("Animacy") != "Anim":
                continue
            if token.feats.get("Number") != "Sing" or token.feats.get("Case") != "Nom":
                continue
            # Grammatically gendered generic nouns and common-gender nouns do
            # not establish the person's gender.
            if (token.lemma or "").casefold() in {"человек", "лицо", "личность"}:
                return None
            parses = vocabulary.parse(token.text) if vocabulary else ()
            if any("ms-f" in str(parse.tag) for parse in parses):
                return None
            gender = token.feats.get("Gender")
            return gender if gender in {"Masc", "Fem"} else None
        return None
    except Exception as error:
        logger.warning("Respondent grammar unavailable (error_type=%s)", type(error).__name__)
        return None


def shifts_possessive_referent(question: str, answer: str) -> bool:
    """Detect the same possessed noun moving between addressed speakers.

    Only explicit second-person questions with matching noun lemmas are checked.
    This is a conservative signal, not general coreference resolution.
    """
    if "?" not in answer or any(mark in answer for mark in ('«', '»', '“', '”', '"')):
        return False
    import re
    if not (re.search(r"\b(?:тво|сво)\w*\b", question, re.I)
            and re.search(r"\b(?:тво|сво)\w*\b", answer, re.I)):
        return False
    try:
        source = _grammar_document(question)
        target = _grammar_document(answer)
        def nouns_with_possessive(doc, allowed):
            tokens = doc.tokens[:MAX_TOKENS]
            by_id = {token.id: token for token in tokens}
            found = set()
            for token in tokens:
                if (token.lemma or "").casefold() not in allowed:
                    continue
                noun = by_id.get(token.head_id)
                if noun and noun.pos == "NOUN" and noun.lemma:
                    found.add(noun.lemma.casefold().replace("ё", "е"))
            return found
        source_tokens = source.tokens[:MAX_TOKENS]
        source_addressed = any(token.text.casefold() == "ты" and token.rel in {"nsubj", "nsubj:pass"}
                               for token in source_tokens)
        source_addressed = source_addressed or any(token.pos == "VERB" and token.feats.get("Mood") == "Imp"
                                                   for token in source_tokens)
        source_nouns = nouns_with_possessive(source, {"твой", "свой"} if source_addressed else {"твой"})
        target_tokens = target.tokens[:MAX_TOKENS]
        addressed = any(token.text.casefold() == "ты" and token.rel in {"nsubj", "nsubj:pass"}
                        for token in target_tokens)
        addressed = addressed or any(token.pos == "VERB" and token.feats.get("Mood") == "Imp"
                                      for token in target_tokens)
        return bool(source_nouns and addressed and source_nouns & nouns_with_possessive(target, {"твой", "свой"}))
    except Exception as error:
        logger.warning("Grammatical perspective unavailable (error_type=%s)", type(error).__name__)
        return False
