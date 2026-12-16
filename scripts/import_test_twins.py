"""Import user-supplied DOCX test templates; default operation is read-only preview."""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docx import Document
from db.connection import SessionLocal, engine
from db.models import Base, TestTwinBinding, TestTwinSelection, TestTwinTemplate, TwinProfile
from services.core.onboarding_service import _create_profile, _embedding

FIELD_MAP = (
    ("стиль общения", "style.pace"), ("любимые темы", "style.fav_topics"),
    ("запретные темы", "style.avoided_topics"), ("уровень объяснений", "style.explanations"),
    ("отношение к тяжелым", "style.stress"), ("отношение к тяжёлым", "style.stress"),
    ("лексика и тон", "style.tone"), ("инициатива в диалоге", "style.initiative"),
    ("оформление текста", "style.punctuation"), ("юмор", "style.humor"), ("чувство юмора", "style.humor"),
    ("мышление и логика", "character.decisions"), ("отношение ко времени", "character.time"),
    ("отношение к переменам", "character.changes"), ("выражение радости", "character.joy"),
    ("выражение гнева", "character.anger"), ("отношение к ошибкам", "character.mistakes"),
    ("реакция на успех", "character.success_support"), ("реакция на неудачу", "character.failure_support"),
    ("талант", "character.abilities"), ("круг общения", "world.social_circle"),
    ("базовое мировоззрение", "world.outlook"), ("интересы", "world.interests"),
    ("иерархия ценностей", "world.values"), ("презираемые качества", "world.despised_qualities"),
    ("религиозные и политические", "fundamental.religion_politics"),
    ("триггер воспоминаний", "world.character_influence"),
    ("поведение в последний год", "subject.last_year"), ("пользователь", "subject.respondent_relationship"),
)


def read_document(path: Path) -> list[str]:
    doc = Document(path)
    if doc.tables:
        raise ValueError(f"Tables require explicit mapping: {path.name}")
    return [p.text.strip() for p in doc.paragraphs if p.text.strip()]


def parse_profile(paragraphs: list[str], alias: str) -> dict[str, str]:
    answers = {"subject.alias": alias}
    current = "subject.age_role"
    generated = 0
    blocks = {"1": "style", "2": "character", "3": "world", "4": "fundamental"}
    current_block = "subject"
    for paragraph in paragraphs:
        block = re.match(r"блок\s*(\d)", paragraph, re.I)
        if block:
            current_block = blocks.get(block.group(1), current_block)
            current = None
            continue
        clean = re.sub(r"^\s*\d+[.)]\s*", "", paragraph).strip()
        label = clean.split(":", 1)[0].strip().casefold()
        field = next((target for prefix, target in FIELD_MAP if label.startswith(prefix)), None)
        if field:
            current = field
            content = clean.split(":", 1)[1].strip() if ":" in clean else clean
            if content:
                answers[current] = (answers.get(current, "") + "\n" + content).strip()
            if field == "style.avoided_topics" and content:
                answers["boundaries.avoid"] = content
        elif current == "world.character_influence":
            answers[current] = (answers.get(current, "") + "\n" + clean).strip()
        elif current and current not in {"subject.age_role"} and ":" not in clean:
            answers[current] = (answers.get(current, "") + "\n" + clean).strip()
        else:
            generated += 1
            current = f"{current_block}.source_detail_{generated}"
            answers[current] = clean
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("andrey", "mikhail", "oleg", "oleg_chat"):
        parser.add_argument("--" + key.replace('_', '-'), required=True, type=Path)
    parser.add_argument("--apply", action="store_true", help="Create missing test templates; never overwrite existing templates")
    args = parser.parse_args()
    docs = {key: read_document(getattr(args, key)) for key in ("andrey", "mikhail", "oleg")}
    names = {"andrey": "Андрей", "mikhail": "Михаил", "oleg": "Олег"}
    profiles = {key: parse_profile(docs[key], names[key]) for key in docs}
    source = "\n\n".join(read_document(args.oleg_chat))
    for key in profiles:
        print(f"{key}: fields={len(profiles[key])} characters={sum(map(len, profiles[key].values()))}")
    print(f"oleg_chat: characters={len(source)}")
    if not args.apply:
        print("mode=preview; no database changes")
        return
    Base.metadata.create_all(bind=engine, tables=[TestTwinTemplate.__table__, TestTwinBinding.__table__, TestTwinSelection.__table__])
    with SessionLocal() as db:
        for key in ("andrey", "mikhail", "oleg"):
            if db.get(TestTwinTemplate, key):
                print(f"{key}: existing template retained")
                continue
            twin_id, embedding_error = _create_profile(db, profiles[key], source if key == "oleg" else None, _embedding)
            profile = db.get(TwinProfile, twin_id)
            profile.status = "test_template"
            profile.current_state = "SETUP"
            profile.activated_at = None
            db.add(TestTwinTemplate(key=key, twin_id=twin_id, source_text=source if key == "oleg" else None))
            db.commit()
            print(f"{key}: saved; embeddings_unavailable={embedding_error}")


if __name__ == "__main__":
    main()
