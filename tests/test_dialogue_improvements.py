import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("DB_USER", "synthetic")
os.environ.setdefault("DB_PASSWORD", "synthetic")
os.environ.setdefault("DB_NAME", "synthetic")

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from db.models import Base, TwinMemory, TwinProfile
from services.core.chat_service import (_lexical_memory_fallback, _format_retrieved_memories,
                                        _retry_grounded_answer, _grounding_verdict, _generate_clarification,
                                        _profile_style_hints, _respondent_context_hints,
                                        _select_profile_lines, _dialogue_verdict,
                                        _has_recipient_role_error)


class DialogueImprovementsTests(unittest.TestCase):
    def test_lexical_fallback_limits_search_to_profile_and_excludes_style(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        Session = sessionmaker(bind=engine, expire_on_commit=False)
        with Session() as session:
            first = TwinProfile(name="A", status="active", current_state="ACTIVE")
            other = TwinProfile(name="B", status="active", current_state="ACTIVE")
            session.add_all([first, other]); session.flush()
            session.add_all([
                TwinMemory(twin_id=first.id, content="Ребёнок ходил в школу", source_type="uploaded_material"),
                TwinMemory(twin_id=first.id, content="Ребёнок пример стиля", source_type="style_example"),
                TwinMemory(twin_id=other.id, content="Ребёнок из другого профиля", source_type="uploaded_material"),
            ])
            session.commit(); first_id = first.id
        hints = SimpleNamespace(nouns=("ребёнок",))
        with (patch("services.core.chat_service.SessionLocal", Session),
              patch("services.core.natasha_features.extract_natasha_features", return_value=hints),
              patch("services.core.chat_service._profile_terms", return_value={"lemma:ребёнок"})):
            found = _lexical_memory_fallback("Что о ребёнке?", first_id, 3)
        self.assertEqual(len(found), 1)
        self.assertIn("школу", found[0].content)
        self.assertIsNone(found[0].similarity)
        self.assertIn("retrieval=lexical_candidate", _format_retrieved_memories(found))
        engine.dispose()

    def test_retry_includes_style_and_does_not_make_it_evidence(self):
        question = "Мне грустно"
        style = "Примеры речевой манеры; это не биографические факты и не фразы для дословного повтора. Авторство не подтверждено:\nпример"
        messages = [{"role": "system", "content": style}, {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.return_value = {"message": {"content": "Слышу тебя."}}
        with (patch("services.core.chat_service.prepare_search_query", return_value=question),
              patch("services.core.chat_service._audit_grounded_answer", return_value=True),
              patch("services.core.chat_service._dialogue_verdict", return_value=True)):
            self.assertEqual(_retry_grounded_answer(client, messages, question, "Факты профиля"), "Слышу тебя.")
        payload = json.loads(client.chat.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload["style_examples"], [style])
        self.assertNotIn("пример", payload["evidence"])

    def test_emotional_reply_retries_question_and_stays_fact_checked(self):
        question = "Мне грустно и я скучаю"
        messages = [{"role": "system", "content": "Манера: тепло и кратко"},
                    {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.side_effect = [{"message": {"content": "Почему тебе грустно?"}},
                                   {"message": {"content": "Я слышу твои слова."}}]
        with (patch("services.core.chat_service._audit_grounded_answer", return_value=True) as factual,
              patch("services.core.chat_service._dialogue_verdict", return_value=True)):
            answer = _generate_clarification(client, messages, question, "", emotional_only=True)
        self.assertEqual(answer, "Я слышу твои слова.")
        self.assertNotIn("?", answer)
        factual.assert_called_once()
        self.assertEqual(client.chat.call_count, 2)
        instructions = client.chat.call_args.kwargs["messages"][-2]["content"]
        self.assertIn("без встречного вопроса", instructions)

    def test_unknown_fact_clarification_is_generated_from_question(self):
        question = "Каким был твой старый знакомый?"
        messages = [{"role": "user", "content": question}]
        client = MagicMock()
        client.chat.return_value = {"message": {"content": "Не припоминаю. Расскажешь, что ты о нём знаешь?"}}
        with (patch("services.core.chat_service._audit_grounded_answer", return_value=True),
              patch("services.core.chat_service._dialogue_verdict", return_value=True)):
            answer = _generate_clarification(client, messages, question, "")
        self.assertIn("?", answer)
        self.assertNotIn("старый знакомый", answer)
        self.assertEqual(client.chat.call_args.kwargs["messages"][-1]["content"], question)

    def test_compact_retries_keep_profile_style_without_other_people_facts(self):
        style = json.dumps({"category": "STYLE_GUIDANCE", "field_id": "style.tone", "answer": "Пишет сдержанно"}, ensure_ascii=False)
        fact = json.dumps({"category": "SUBJECTIVE_PROFILE_ANSWER", "field_id": "biography.family", "answer": "Другая запись"}, ensure_ascii=False)
        messages = [{"role": "system", "content": "Следующие строки — данные анкеты\n" + style + "\n" + fact}]
        self.assertEqual(_profile_style_hints(messages), [style])

    def test_repair_uses_available_evidence_across_profiles(self):
        cases = [
            ("Что ты любила фотографировать?", "Вымышленный профиль: любила фотографировать птиц.", "Я любила фотографировать птиц."),
            ("Какая музыка тебе нравилась?", "Вымышленный профиль: любил джаз.", "Мне нравился джаз."),
            ("Чем ты занимался на кухне?", "Вымышленный профиль: любил готовить супы.", "Я любил готовить супы."),
        ]
        for question, evidence, candidate in cases:
            with self.subTest(question=question):
                client = MagicMock()
                client.chat.return_value = {"message": {"content": candidate}}
                messages = [{"role": "user", "content": question}]
                with (patch("services.core.chat_service._audit_grounded_answer", return_value=True) as audit,
                      patch("services.core.chat_service._dialogue_verdict", return_value=True)):
                    answer = _generate_clarification(client, messages, question, evidence)
                self.assertEqual(answer, candidate)
                prompt = client.chat.call_args.kwargs["messages"]
                self.assertTrue(any(evidence in m["content"] for m in prompt if m["role"] == "system"))
                audit.assert_called_once()

    def test_unhelpful_question_is_retried_with_history(self):
        question = "Какие места тебе нравилось фотографировать?"
        history = [{"role": "user", "content": "Я вспомнила про твою камеру."},
                   {"role": "assistant", "content": "Расскажи, что ты помнишь."},
                   {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.side_effect = [{"message": {"content": "Какие места мне нравилось фотографировать?"}},
                                   {"message": {"content": "С чем у тебя связаны эти фотографии?"}}]
        with (patch("services.core.chat_service._audit_grounded_answer", return_value=True),
              patch("services.core.chat_service._dialogue_verdict", side_effect=[False, True])):
            answer = _generate_clarification(client, history, question, "")
        self.assertEqual(answer, "С чем у тебя связаны эти фотографии?")
        self.assertEqual(client.chat.call_count, 2)
        self.assertIn(history[0], client.chat.call_args.kwargs["messages"])

    def test_repair_after_rejected_claim_generates_contextual_question(self):
        question = "Какая музыка тебе нравилась?"
        history = [{"role": "user", "content": "Я вспомнила про твою коллекцию."},
                   {"role": "assistant", "content": "Рад, что ты её помнишь."},
                   {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.side_effect = [{"message": {"content": "Я всегда слушал джаз."}},
                                   {"message": {"content": "Что тебе запомнилось из той коллекции?"}}]
        with (patch("services.core.chat_service._audit_grounded_answer", side_effect=[False, True]) as audit,
              patch("services.core.chat_service._dialogue_verdict", return_value=True)):
            answer = _generate_clarification(client, history, question, "Музыкальные предпочтения неизвестны.")
        self.assertEqual(answer, "Что тебе запомнилось из той коллекции?")
        self.assertEqual(audit.call_count, 2)
        repair_prompt = client.chat.call_args.kwargs["messages"]
        self.assertIn("не переноси", repair_prompt[-2]["content"])
        self.assertEqual(repair_prompt[-1]["content"], question)

    def test_respondent_context_reaches_retries_for_different_profiles(self):
        for relationship in ("взрослая дочь", "старый друг", "супруга"):
            with self.subTest(relationship=relationship):
                role = json.dumps({"field_id": "subject.respondent_relationship", "answer": relationship}, ensure_ascii=False)
                messages = [{"role": "system", "content": "Сведения о собеседнике: данные\n" + role},
                            {"role": "user", "content": "Что ты помнишь о поездке?"}]
                self.assertEqual(_respondent_context_hints(messages), [role])
                client = MagicMock()
                client.chat.return_value = {"message": {"content": "Какие детали тебе запомнились?"}}
                with (patch("services.core.chat_service._audit_grounded_answer", return_value=True),
                      patch("services.core.chat_service._dialogue_verdict", return_value=True)):
                    _generate_clarification(client, messages, messages[-1]["content"], "")
                sent = client.chat.call_args.kwargs["messages"]
                self.assertTrue(any(relationship in m["content"] and "не двойник" in m["content"] for m in sent))

    def test_retry_and_dialogue_checker_receive_respondent_separately(self):
        role = json.dumps({"field_id": "subject.respondent_relationship", "answer": "подруга"}, ensure_ascii=False)
        messages = [{"role": "system", "content": "Сведения о собеседнике\n" + role},
                    {"role": "user", "content": "Каким был твой родственник?"}]
        client = MagicMock(); client.chat.return_value = {"message": {"content": "Что тебе о нём рассказывали?"}}
        with (patch("services.core.chat_service._audit_grounded_answer", return_value=True),
              patch("services.core.chat_service._dialogue_verdict", return_value=True)):
            _retry_grounded_answer(client, messages, messages[-1]["content"], "Сведений нет")
        payload = json.loads(client.chat.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload["respondent_context"], [role])
        self.assertNotIn("подруга", payload["evidence"])
        client.chat.return_value = {"message": {"content": '{"acceptable": false}'}}
        self.assertFalse(_dialogue_verdict(client, messages[-1]["content"], "Каким был твой родственник?", "", messages[:-1]))
        check = json.loads(client.chat.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(check["respondent_context"], [role])

    def test_relationship_has_priority_under_tight_profile_budget(self):
        role = json.dumps({"field_id": "subject.respondent_relationship", "answer": "взрослая дочь"}, ensure_ascii=False)
        fact = json.dumps({"field_id": "world.interests", "answer": "Любил музыку"}, ensure_ascii=False)
        lines, omitted = _select_profile_lines([fact, role], len(role)+1, "Что помнишь?", [])
        self.assertIn(role, lines)
        self.assertIn("world.interests", omitted)

    def test_grammar_uses_profile_gender_and_respects_user_self_description(self):
        def context(description, user_text):
            role = json.dumps({"field_id": "subject.respondent_relationship", "answer": description}, ensure_ascii=False)
            return [{"role": "system", "content": "Сведения о собеседнике\n" + role},
                    {"role": "user", "content": user_text}]
        q = "Давай вспомним прошлый праздник."
        female = context("взрослая дочь", q)
        male = context("старый друг", q)
        uncertain = context("близкий человек", q)
        self.assertTrue(_has_recipient_role_error(q, "Как ты отмечал праздник?", female))
        self.assertFalse(_has_recipient_role_error(q, "Как ты отмечала праздник?", female))
        self.assertTrue(_has_recipient_role_error(q, "Как ты отмечала праздник?", male))
        self.assertFalse(_has_recipient_role_error(q, "Как ты отмечал праздник?", uncertain))
        correction = context("взрослая дочь", "Я устал и хочу вспомнить праздник.")
        self.assertFalse(_has_recipient_role_error(correction[-1]["content"], "Что ты делал в тот день?", correction))
        self.assertTrue(_has_recipient_role_error(correction[-1]["content"], "Что ты делала в тот день?", correction))

    def test_grammar_detects_swapped_possession_without_person_specific_rules(self):
        q = "Каким был твой родственник?"
        role = json.dumps({"field_id": "subject.respondent_relationship", "answer": "старый друг"}, ensure_ascii=False)
        messages = [{"role": "system", "content": "Сведения о собеседнике\n" + role},
                    {"role": "user", "content": q}]
        self.assertTrue(_has_recipient_role_error(q, "Мог бы ты рассказать о своём родственнике?", messages))
        self.assertFalse(_has_recipient_role_error(q, "Что ты знаешь о моём родственнике?", messages))
        q2 = "Как ты заботился о своей собаке?"
        self.assertTrue(_has_recipient_role_error(q2, "Как ты заботился о своей собаке?", []))

    def test_grammar_abstains_when_natasha_unavailable(self):
        with patch("services.core.natasha_features._pipeline", side_effect=RuntimeError("synthetic")):
            self.assertFalse(_has_recipient_role_error("Каким был твой друг?", "Каким был твой друг?", []))

    def test_questions_use_focused_verification(self):
        client = MagicMock()
        client.chat.return_value = {"message": {"content": "{\"supported\": true}"}}
        self.assertTrue(_grounding_verdict(client, "Каким был отец?", "Как ты его помнишь?", ""))
        instruction = client.chat.call_args.kwargs["messages"][0]["content"]
        self.assertIn("неподтверждённое", instruction)
        self.assertIn("такой вопрос сам по себе не утверждает факты", instruction)

    def test_grounding_instruction_distinguishes_support_from_factual_claims(self):
        client = MagicMock()
        client.chat.return_value = {"message": {"content": "{\"supported\": true}"}}
        self.assertTrue(_grounding_verdict(client, "Мне грустно", "Слышу тебя.", ""))
        instruction = client.chat.call_args.kwargs["messages"][0]["content"]
        self.assertIn("бережную поддержку", instruction)
        self.assertIn("точно чувствовал", instruction)


if __name__ == "__main__":
    unittest.main()
