import json
import os
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("DB_USER", "synthetic")
os.environ.setdefault("DB_PASSWORD", "synthetic")
os.environ.setdefault("DB_NAME", "synthetic")

from services.core.chat_service import (
    RetrievalResult, _build_context_messages, _confuses_respondent_role, _contains_personal_denial, _exposes_missing_source, _followup_omits_referent, _generate_clarification, _has_unseen_identifiers, _narrates_subject_in_third_person, _prioritize_evidence, _retry_grounded_answer,
    _profile_terms, _select_profile_lines, _term_overlap, chat, needs_search_query_rewrite,
    prepare_search_query, should_search_memory,
)


class IdentityDisclosureTests(unittest.TestCase):
    def test_self_description_is_rejected_in_ordinary_conversation(self):
        from services.core.chat_service import _unprompted_identity_disclosure
        for question in ("Как дела?", "Чем занят?", "Я скучаю по тебе"):
            self.assertTrue(_unprompted_identity_disclosure(
                "Я цифровой образ и существую для помощи в ответах.", question))
            self.assertTrue(_unprompted_identity_disclosure("Я языковая модель.", question))
        self.assertFalse(_unprompted_identity_disclosure("Рада тебя слышать.", "Как дела?"))

    def test_direct_identity_questions_allow_honest_answer(self):
        from services.core.chat_service import _unprompted_identity_disclosure
        for question in ("Ты настоящий?", "Ты цифровой двойник?", "Кто отвечает?", "Ты ли это?"):
            self.assertFalse(_unprompted_identity_disclosure("Я цифровой образ.", question))


class QuestionnaireContextTests(unittest.TestCase):
    def test_history_preserves_prior_greeting_and_current_turn(self):
        history = [{"role": "user", "content": "Добрый вечер"},
                   {"role": "assistant", "content": "Добрый вечер! Рад тебя слышать."}]
        messages = _build_context_messages("Общие инструкции", history, "Как прошёл день?", (), None)
        self.assertIn(history[1], messages)
        self.assertEqual(messages[-1], {"role": "user", "content": "Как прошёл день?"})

    def test_retry_receives_recent_conversation(self):
        question = "А как у тебя?"
        messages = [{"role": "system", "content": "Правила"},
                    {"role": "user", "content": "Как ты?"},
                    {"role": "assistant", "content": "Привет, нормально."},
                    {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.return_value = {"message": {"content": "Рад тебя слышать."}}
        with (patch("services.core.chat_service.prepare_search_query", return_value=question),
              patch("services.core.chat_service._audit_grounded_answer", return_value=True),
              patch("services.core.chat_service._dialogue_verdict", return_value=True)):
            _retry_grounded_answer(client, messages, question, "Данные профиля")
        payload = json.loads(client.chat.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload["recent_dialogue"], messages[1:-1])
    def test_long_answer_selects_relevant_excerpt(self):
        line = json.dumps({"field_id": "biography.life", "question": "Биография",
                           "answer": "Посторонние сведения. " * 100 + "Родственника звали Артём."}, ensure_ascii=False)
        selected, omitted = _select_profile_lines([line], 1000, "Как звали Артёма?", [])
        content = " ".join(selected)
        self.assertIn("Артём", content)
        self.assertIn('"excerpt": true', content)
        self.assertIn("biography.life", omitted)

    def test_short_followup_considers_history(self):
        history = [{"role": "user", "content": "Расскажи о работе."}]
        self.assertTrue(should_search_memory("Где работал?", history))
        self.assertTrue(needs_search_query_rewrite("Где работал?", history))
        self.assertTrue(should_search_memory("Привет", history))
        self.assertTrue(should_search_memory("Где работал?", []))

    def test_verifier_evidence_prioritizes_late_relevant_passage(self):
        pieces = ["Данные: нерелевантное " * 500, "Данные: человек любил фотографию."]
        result = _prioritize_evidence("Что известно о фотографии?", pieces, limit=400)
        self.assertIn("фотографию", result)
        self.assertLessEqual(len(result), 400)

    def test_father_and_mother_terms_match_questionnaire_synonyms(self):
        self.assertGreater(_term_overlap(_profile_terms("как звали твоего папу"), _profile_terms("отец Пётр")), 0)
        self.assertGreater(_term_overlap(_profile_terms("кем была мама"), _profile_terms("мать работала учителем")), 0)
        self.assertEqual(_term_overlap(_profile_terms("папу"), _profile_terms("мать")), 0)

    def test_current_relative_outranks_previous_family_topics(self):
        father = json.dumps({"field_id": "biography.close_circle", "question": "Семья", "answer": "Отец Пётр был контролёром."}, ensure_ascii=False)
        mother = json.dumps({"field_id": "biography.close_circle", "question": "Семья", "answer": "Мать Ольга работала учителем."}, ensure_ascii=False)
        history = [{"role": "user", "content": "Как звали маму?"},
                   {"role": "assistant", "content": "Мама была инженером."}]
        question = "Какое имя было у твоего папы?"
        query = prepare_search_query(question, history)
        self.assertEqual(query, question)
        chosen, _ = _select_profile_lines([mother, father], len(father) + 2, question, history, query)
        self.assertIn(father, chosen)
        self.assertNotIn(mother, chosen)
        self.assertIn(father, _prioritize_evidence(question, [mother, father], limit=max(len(father) + 1, 101)))

    def test_followup_search_does_not_copy_assistant_hallucination(self):
        history = [{"role": "user", "content": "Расскажи о папе"},
                   {"role": "assistant", "content": "Он работал инженером на Марсе."}]
        query = prepare_search_query("Как его звали?", history)
        self.assertIn("Расскажи о папе", query)
        self.assertNotIn("Марсе", query)

    def test_explicit_new_topic_does_not_inherit_previous_question(self):
        history = [{"role": "user", "content": "Где работал твой дед?"},
                   {"role": "assistant", "content": "Он работал в школе."}]
        question = "Помнишь историю про старую собаку?"
        self.assertEqual(prepare_search_query(question, history), question)

    def test_pronoun_followup_prioritizes_previous_user_topic(self):
        relevant = json.dumps({"field_id": "world.character_influence", "question": "Воспоминания", "answer": "Дед Александр работал портным."}, ensure_ascii=False)
        unrelated = json.dumps({"field_id": "world.character_influence", "question": "Воспоминания", "answer": "Его друг работал инженером."}, ensure_ascii=False)
        history = [{"role": "user", "content": "Расскажи о своём деде."}]
        question = "Как его звали и кем он работал?"
        chosen, _ = _select_profile_lines([unrelated, relevant], max(len(relevant), len(unrelated)) + 1, question, history)
        self.assertIn(relevant, chosen)
        self.assertNotIn(unrelated, chosen)

    def test_followup_does_not_assign_relatives_identity_to_the_speaker(self):
        history = [{"role": "user", "content": "Расскажи о своём дедушке."},
                   {"role": "assistant", "content": "Он жил в другом городе."},
                   {"role": "user", "content": "Как его звали?"}]
        self.assertTrue(_followup_omits_referent("Меня звали Сергеем.", "Как его звали?", history))
        self.assertFalse(_followup_omits_referent("Моего дедушку звали Сергеем.", "Как его звали?", history))
        self.assertFalse(_followup_omits_referent("Не помню, как его звали.", "Как его звали?", history))

    def test_clarification_generated_for_actual_question_and_verified(self):
        client = MagicMock()
        client.chat.side_effect = [
            {"message": {"content": "Не знаю, о какой поездке речь. Уточнишь?"}},
            {"message": {"content": '{"supported": true}'}},
            {"message": {"content": '{"supported": true}'}},
            {"message": {"content": '{"acceptable": true}'}},
        ]
        messages = [{"role": "system", "content": "правила"},
                    {"role": "user", "content": "Где мы отдыхали?"}]
        result = _generate_clarification(client, messages, "Где мы отдыхали?", "")
        self.assertIn("поездке", result)
        self.assertEqual(client.chat.call_count, 4)
        self.assertEqual(client.chat.call_args_list[0].kwargs["messages"][-1]["content"], "Где мы отдыхали?")

    def test_clarification_rejects_unverified_claim_and_handles_error(self):
        client = MagicMock()
        client.chat.side_effect = [{"message": {"content": "Мы были в Париже?"}},
                                   {"message": {"content": "Где мы были?"}},
                                   {"message": {"content": '{"supported": true}'}},
                                   {"message": {"content": '{"acceptable": true}'}}]
        messages = [{"role": "user", "content": "Где?"}]
        result = _generate_clarification(client, messages, "Где?", "")
        self.assertNotIn("Париже", result)
        self.assertIn("Где мы были", result)
        client.chat.side_effect = ConnectionError("synthetic")
        self.assertIn("технической ошибки", _generate_clarification(client, messages, "Где?", ""))

    def test_source_disclosure_is_regenerated_as_contextual_question(self):
        client = MagicMock()
        client.chat.side_effect = [
            {"message": {"content": "Брат не упоминается в материалах, поэтому имя неизвестно."}},
            {"message": {"content": "Не уверен, что помню. А что ты о нём знаешь?"}},
            {"message": {"content": '{"supported": true}'}},
            {"message": {"content": '{"supported": true}'}},
            {"message": {"content": '{"acceptable": true}'}},
        ]
        question = "А как звали твоего брата?"
        messages = [{"role": "user", "content": question}]
        answer = _generate_clarification(client, messages, question, "")
        self.assertIn("?", answer)
        self.assertNotIn("материал", answer)
        self.assertEqual(client.chat.call_count, 5)
        self.assertTrue(_exposes_missing_source("Брат не упоминается в материалах", question))
        self.assertFalse(_exposes_missing_source("В материалах есть запись.", "Что написано в материалах?"))

    def test_bare_uncertainty_prompts_contextual_question(self):
        from services.core.chat_service import _needs_contextual_clarification
        self.assertTrue(_exposes_missing_source("Я не могу ответить, у меня нет информации о брате.", "Как его звали?"))
        self.assertTrue(_needs_contextual_clarification("Не припоминаю.", "Как его звали?"))
        self.assertTrue(_needs_contextual_clarification("Это было в Москве, но я не помню год.", "Где и когда это было?"))
        self.assertFalse(_needs_contextual_clarification("Не припоминаю. Можешь напомнить?", "Как его звали?"))
        self.assertFalse(_needs_contextual_clarification("Не помню.", "Не задавай вопросов: где это было?"))
        self.assertFalse(_needs_contextual_clarification("Не знаю, что сказать.", "Я по тебе скучаю."))

    def test_clarification_retries_bare_uncertainty(self):
        client = MagicMock()
        client.chat.side_effect = [
            {"message": {"content": "Я не помню."}},
            {"message": {"content": "Не припоминаю. Можешь напомнить, как его звали?"}},
            {"message": {"content": '{"supported": true}'}},
            {"message": {"content": '{"supported": true}'}},
            {"message": {"content": '{"acceptable": true}'}},
        ]
        question = "Как звали твоего брата?"
        result = _generate_clarification(client, [{"role": "user", "content": question}], question, "")
        self.assertIn("?", result)
        self.assertNotIn("нет информации", result)

    def test_self_reference_and_data_disclosure_are_detected(self):
        identity = json.dumps({"field_id": "subject.alias", "name": "Иван"}, ensure_ascii=False)
        messages = [{"role": "system", "content": "Следующие строки — данные анкеты\n" + identity}]
        self.assertTrue(_exposes_missing_source("В доступных данных имя не указано.", "Как звали брата?"))
        self.assertTrue(_narrates_subject_in_third_person("У Ивана был брат.", "Как звали твоего брата?", messages))
        self.assertFalse(_narrates_subject_in_third_person("Моего брата звали Иван.", "Как звали твоего брата?", messages))
        self.assertFalse(_narrates_subject_in_third_person("Иван — цифровой образ.", "Кто такой Иван?", messages))

    def test_speaker_does_not_take_role_of_questionnaire_respondent(self):
        role = json.dumps({"field_id": "subject.respondent_relationship", "answer": "взрослая дочь, живёт отдельно"}, ensure_ascii=False)
        messages = [{"role": "system", "content": "Следующие строки — данные анкеты\n" + role}]
        self.assertTrue(_confuses_respondent_role("Я — взрослая дочь этого человека.", messages))
        self.assertFalse(_confuses_respondent_role("Моя дочь стала врачом.", messages))
        self.assertFalse(_confuses_respondent_role("Я был инженером.", messages))

    def test_respondent_and_subject_are_separately_labelled_in_context(self):
        role = json.dumps({"field_id": "subject.respondent_relationship", "answer": "взрослая дочь"}, ensure_ascii=False)
        fact = json.dumps({"field_id": "biography.other", "answer": "Он работал химиком."}, ensure_ascii=False)
        system = "Правила\n<PROFILE_DATA>\n" + role + "\n" + fact + "\n</PROFILE_DATA>"
        messages = _build_context_messages(system, [], "Кем ты работал?", (), None)
        source = next(m["content"] for m in messages if "Следующие строки — данные анкеты" in m["content"])
        respondent = next(m["content"] for m in messages if "Сведения о собеседнике" in m["content"])
        self.assertIn("химиком", source)
        self.assertNotIn("взрослая дочь", source)
        self.assertIn("взрослая дочь", respondent)
        self.assertTrue(_confuses_respondent_role("Я взрослая дочь этого человека.", messages))

    def test_tight_context_keeps_profile_before_old_history(self):
        line = json.dumps({"field_id": "biography.close_circle", "question": "Семья", "answer": "Мой отец Сергей работал электриком."}, ensure_ascii=False)
        system = "Правила\n<PROFILE_DATA>\n" + line + "\n</PROFILE_DATA>"
        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "Старый разговор. " * 18} for i in range(6)]
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": "900", "OLLAMA_RESPONSE_RESERVE_TOKENS": "100"}):
            messages = _build_context_messages(system, history, "Кем работал мой отец?", (), None)
        self.assertIn("электриком", "\n".join(m["content"] for m in messages if m["role"] == "system"))
        self.assertLess(sum(m["role"] in {"assistant", "user"} for m in messages), 7)

    def test_long_profile_keeps_specific_relative_under_tight_budget(self):
        identity = json.dumps({"category": "IDENTITY_LABEL", "field_id": "subject.alias", "name": "Иван"}, ensure_ascii=False)
        distractor = json.dumps({"field_id": "world.social_circle", "question": "Семья", "answer": "У человека была большая семья."}, ensure_ascii=False)
        memory = json.dumps({"category": "SUBJECTIVE_PROFILE_ANSWER", "field_id": "world.character_influence",
                             "question": "Воспоминания", "answer": ("О разных воспоминаниях. " * 50 +
                             "Его отец Сергей работал электриком. Мать Анна была учителем. " + "Другие события. " * 50)}, ensure_ascii=False)
        for question, wanted in (("Как звали твоего папу?", "Сергей"), ("Как звали твою маму?", "Анна")):
            lines, _ = _select_profile_lines([identity, distractor, memory], 500, question, [])
            self.assertIn(wanted, "\n".join(lines))

    def test_bare_subject_name_does_not_answer_relative_name(self):
        from services.core.chat_service import _bare_subject_name_for_relative
        identity = json.dumps({"category": "IDENTITY_LABEL", "field_id": "subject.alias", "name": "Иван"}, ensure_ascii=False)
        messages = [{"role": "system", "content": "Следующие строки — данные анкеты\n" + identity}]
        self.assertTrue(_bare_subject_name_for_relative("Иван.", "Как зовут твою маму?", messages))
        self.assertFalse(_bare_subject_name_for_relative("Моего отца звали Иван.", "Как звали отца?", messages))
        self.assertFalse(_bare_subject_name_for_relative("Иван.", "Как тебя зовут?", messages))

    def test_unverified_clarifications_do_not_assert_a_fact(self):
        client = MagicMock()
        client.chat.side_effect = [{"message": {"content": "Мы ездили в Париж?"}}] * 3
        answer = _generate_clarification(client, [{"role": "user", "content": "Где мы были?"}], "Где мы были?", "")
        self.assertEqual(answer, "Сейчас не удалось подготовить ответ. Попробуй позже.")
        self.assertNotIn("Париж", answer)

    def test_verifier_failure_is_not_treated_as_missing_personal_fact(self):
        client = MagicMock()
        client.chat.side_effect = [
            {"message": {"content": "Не уверен. Что ты об этом помнишь?"}},
            ConnectionError("synthetic"),
        ] * 3
        answer = _generate_clarification(client, [{"role": "user", "content": "Как звали брата?"}], "Как звали брата?", "")
        self.assertIn("технической ошибки", answer)

    def test_missing_info_is_not_turned_into_denial(self):
        client = MagicMock()
        client.chat.side_effect = [
            {"message": {"content": "Я не имею брата. Ты знаешь, о ком говоришь?"}},
            {"message": {"content": "Не могу вспомнить. А что ты о нём помнишь?"}},
            {"message": {"content": '{"supported": true}'}},
            {"message": {"content": '{"supported": true}'}},
        ]
        question = "Как звали твоего брата?"
        answer = _generate_clarification(client, [{"role": "user", "content": question}], question, "")
        self.assertNotIn("не имею", answer)
        self.assertTrue(_contains_personal_denial("Брата у меня не было"))

    def test_rejected_draft_is_retried_with_existing_questionnaire(self):
        client = MagicMock()
        client.chat.side_effect = [
            {"message": {"content": "Отца звали Сергей, он работал электриком."}},
            {"message": {"content": '{"supported": true}'}},
            {"message": {"content": '{"acceptable": true}'}},
        ]
        question = "Как звали твоего папу и кем он работал?"
        messages = [{"role": "system", "content": "Отец Сергей работал электриком."},
                    {"role": "user", "content": question}]
        result = _retry_grounded_answer(client, messages, question, "Отец Сергей работал электриком.")
        self.assertIn("Сергей", result)
        self.assertIn("электриком", result)
        sent = json.loads(client.chat.call_args_list[0].kwargs["messages"][-1]["content"])
        self.assertEqual(sent["current_message"], question)
        self.assertIn("электриком", sent["evidence"])

    def test_retried_answer_with_fabrication_is_not_returned(self):
        client = MagicMock()
        client.chat.side_effect = [
            {"message": {"content": "Отца звали Сергей, он работал инженером."}},
            {"message": {"content": '{"supported": false}'}},
        ] * 2
        question = "Как звали папу и кем он работал?"
        self.assertIsNone(_retry_grounded_answer(client, [{"role": "user", "content": question}], question, "Отец Сергей работал электриком."))

    def test_unseen_identifiers_are_not_treated_as_facts(self):
        evidence = "Отец Сергей работал электриком и иногда программировал."
        self.assertTrue(_has_unseen_identifiers("Я писал на Паскале и C++.", "На каком языке писал?", evidence))
        self.assertTrue(_has_unseen_identifiers("Я жил в Твери в 1997 году.", "Где ты жил?", evidence))
        self.assertFalse(_has_unseen_identifiers("Моего отца звали Сергеем.", "Как звали твоего отца?", evidence))
        self.assertFalse(_has_unseen_identifiers("Я работал с C++.", "С каким языком работал?", "Я работал с C++."))
        self.assertFalse(_has_unseen_identifiers("Ты спросила о Python.", "Ты писал на Python?", evidence))

    def test_unseen_identifier_cannot_be_approved_by_llm_checker(self):
        from services.core.chat_service import _grounding_verdict
        client = MagicMock()
        client.chat.return_value = {"message": {"content": '{"supported": true}'}}
        result = _grounding_verdict(client, "Какой язык использовал?", "Я писал на Паскале.",
                                    "Он программировал, язык не указан.")
        self.assertFalse(result)
        client.chat.assert_not_called()

    def test_correct_first_sentence_does_not_hide_unverified_second(self):
        from services.core.chat_service import _audit_grounded_answer
        client = MagicMock()
        client.chat.side_effect = [
            {"message": {"content": '{"supported": true}'}},
            {"message": {"content": '{"supported": false}'}},
        ]
        answer = "Мой отец работал электриком. Он всегда считал меня лучшим."
        self.assertFalse(_audit_grounded_answer(client, "Кем был твой отец?", answer,
                                                "Его отец работал электриком."))
        self.assertEqual(client.chat.call_count, 2)

    def test_known_name_not_blocked_by_regex_before_generation(self):
        context = MagicMock()
        context.__enter__.return_value.get.return_value.availability_effective = 1.0
        context.__enter__.return_value.get.return_value.fading_policy_json = None
        analysis = MagicMock(safety_level="none", orientation=None)
        question = "Как звали твоего отца?"
        line = json.dumps({"field_id": "biography.family", "question": "Имя отца", "answer": "Его отец Пётр, контролёр ОТК."}, ensure_ascii=False)
        messages = [{"role": "system", "content": "Следующие строки — данные анкеты\n" + line},
                    {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.side_effect = [{"message": {"content": "Его звали Пётр."}},
                                   {"message": {"content": '{"supported": true}'}},
                                   {"message": {"content": '{"acceptable": true}'}}]
        with (patch("services.core.chat_service.SessionLocal", return_value=context),
              patch("services.core.chat_service.compute_state", return_value="ACTIVE"),
              patch("services.core.chat_service._load_chat_history", return_value=[]),
              patch("services.core.chat_service._previous_crisis_score", return_value=0),
              patch("services.core.chat_service.analyze_message", return_value=analysis),
              patch("services.core.chat_service.prepare_search_query", return_value=question),
              patch("services.core.chat_service.retrieve", return_value=RetrievalResult(memories=(), limitation=None)),
              patch("services.core.chat_service._load_source_text", return_value=None),
              patch("services.core.chat_service.build_system_prompt", return_value="system"),
              patch("services.core.chat_service.fading_steering", return_value=None),
              patch("services.core.chat_service._build_context_messages", return_value=messages),
              patch("services.core.chat_service.get_ollama_client", return_value=client)):
            result = chat(question, 1, "synthetic-user")
        self.assertIn("Пётр", result)
        self.assertEqual(client.chat.call_count, 3)
        check_input = client.chat.call_args_list[1].kwargs["messages"][1]["content"]
        self.assertIn("Имя отца", check_input)
        self.assertIn("biography.family", check_input)

    def test_emotional_reply_is_not_replaced_with_clarification(self):
        context = MagicMock()
        context.__enter__.return_value.get.return_value.availability_effective = 1.0
        context.__enter__.return_value.get.return_value.fading_policy_json = None
        analysis = MagicMock(safety_level="none", orientation=None)
        question = "Прости, я не успела сказать, что люблю тебя и скучаю."
        messages = [{"role": "system", "content": "Отвечай естественно."},
                    {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.side_effect = [{"message": {"content": "Спасибо, что сказала мне это."}},
                                   {"message": {"content": '{"supported": true}'}},
                                   {"message": {"content": '{"acceptable": true}'}}]
        with (patch("services.core.chat_service.SessionLocal", return_value=context),
              patch("services.core.chat_service.compute_state", return_value="ACTIVE"),
              patch("services.core.chat_service._load_chat_history", return_value=[]),
              patch("services.core.chat_service._previous_crisis_score", return_value=0),
              patch("services.core.chat_service.analyze_message", return_value=analysis),
              patch("services.core.chat_service.retrieve", return_value=RetrievalResult(memories=(), limitation=None)),
              patch("services.core.chat_service._load_source_text", return_value=None),
              patch("services.core.chat_service.build_system_prompt", return_value="system"),
              patch("services.core.chat_service.fading_steering", return_value=None),
              patch("services.core.chat_service._build_context_messages", return_value=messages),
              patch("services.core.chat_service.get_ollama_client", return_value=client),
              patch("services.core.chat_service._generate_clarification") as clarification):
            result = chat(question, 1, "synthetic-user")
        self.assertEqual(result, "Спасибо, что сказала мне это.")
        clarification.assert_not_called()
        self.assertEqual(client.chat.call_count, 3)

    def test_emotional_reply_with_invented_fact_still_checked(self):
        client = MagicMock()
        client.chat.return_value = {"message": {"content": '{"supported": false}'}}
        from services.core.chat_service import _grounding_verdict
        result = _grounding_verdict(client, "Я скучаю", "Вспомни нашу поездку в Сочи.", "")
        self.assertFalse(result)

    def test_identity_drift_is_retried_without_retrieval(self):
        context = MagicMock()
        context.__enter__.return_value.get.return_value.availability_effective = 1.0
        context.__enter__.return_value.get.return_value.fading_policy_json = None
        analysis = MagicMock(safety_level="none", orientation=None)
        question = "Как дела?"
        messages = [{"role": "system", "content": "Правила"}, {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.return_value = {"message": {"content": "Я цифровой образ и помогаю отвечать."}}
        with (patch("services.core.chat_service.SessionLocal", return_value=context),
              patch("services.core.chat_service.compute_state", return_value="ACTIVE"),
              patch("services.core.chat_service._load_chat_history", return_value=[]),
              patch("services.core.chat_service._previous_crisis_score", return_value=0),
              patch("services.core.chat_service.analyze_message", return_value=analysis),
              patch("services.core.chat_service.prepare_search_query", return_value=None),
              patch("services.core.chat_service._load_source_text", return_value=None),
              patch("services.core.chat_service.build_system_prompt", return_value="system"),
              patch("services.core.chat_service.fading_steering", return_value=None),
              patch("services.core.chat_service._build_context_messages", return_value=messages),
              patch("services.core.chat_service.get_ollama_client", return_value=client),
              patch("services.core.chat_service._retry_grounded_answer", return_value="Рад тебя слышать.") as retry):
            self.assertEqual(chat(question, 1, "synthetic-user"), "Рад тебя слышать.")
        retry.assert_called_once()
    def test_rejected_emotional_turn_is_reclassified_without_skipping_fact_check(self):
        context = MagicMock()
        context.__enter__.return_value.get.return_value.availability_effective = 1.0
        context.__enter__.return_value.get.return_value.fading_policy_json = None
        analysis = MagicMock(safety_level="none", orientation=None, emotional_only=False)
        question = "Я злилась. Это делает меня плохим человеком?"
        messages = [{"role": "system", "content": "Стиль: спокойно"},
                    {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.return_value = {"message": {"content": "Неподтверждённый ответ."}}
        with (patch("services.core.chat_service.SessionLocal", return_value=context),
              patch("services.core.chat_service.compute_state", return_value="ACTIVE"),
              patch("services.core.chat_service._load_chat_history", return_value=[]),
              patch("services.core.chat_service._previous_crisis_score", return_value=0),
              patch("services.core.chat_service.analyze_message", return_value=analysis),
              patch("services.core.chat_service.retrieve", return_value=RetrievalResult(memories=(), limitation=None)),
              patch("services.core.chat_service._load_source_text", return_value=None),
              patch("services.core.chat_service.build_system_prompt", return_value="system"),
              patch("services.core.chat_service.fading_steering", return_value=None),
              patch("services.core.chat_service._build_context_messages", return_value=messages),
              patch("services.core.chat_service.get_ollama_client", return_value=client),
              patch("services.core.chat_service._check_grounded_answer", return_value=False) as factual,
              patch("services.core.nlp_analyzer.classify_response_intent", return_value="emotional") as classify,
              patch("services.core.chat_service._retry_grounded_answer", return_value="Нет, злиться иногда нормально.") as retry):
            result = chat(question, 1, "synthetic-user")
        self.assertEqual(result, "Нет, злиться иногда нормально.")
        factual.assert_called_once()
        classify.assert_called_once()
        self.assertTrue(retry.call_args.kwargs["emotional_only"])

    def test_anaphoric_search_uses_prior_user_context(self):
        history = [{"role": "user", "content": "Расскажи о соседском коте."},
                   {"role": "assistant", "content": "Я не уверен в подробностях."}]
        query = prepare_search_query("А что тебя в нём забавляло?", history)
        self.assertIn("соседском коте", query)
        self.assertNotIn("не уверен", query)

    def test_irrelevant_answer_is_retried_and_skill_task_does_not_skip_check(self):
        context = MagicMock()
        context.__enter__.return_value.get.return_value.availability_effective = 1.0
        context.__enter__.return_value.get.return_value.fading_policy_json = None
        analysis = MagicMock(safety_level="none", orientation=None)
        question = "Напиши стихотворение"
        messages = [{"role": "system", "content": "Правила"}, {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.return_value = {"message": {"content": "Нерелевантный ответ."}}
        with (patch("services.core.chat_service.SessionLocal", return_value=context),
              patch("services.core.chat_service.compute_state", return_value="ACTIVE"),
              patch("services.core.chat_service._load_chat_history", return_value=[]),
              patch("services.core.chat_service._previous_crisis_score", return_value=0),
              patch("services.core.chat_service.analyze_message", return_value=analysis),
              patch("services.core.chat_service.retrieve", return_value=RetrievalResult(memories=(), limitation=None)),
              patch("services.core.chat_service._load_source_text", return_value=None),
              patch("services.core.chat_service.build_system_prompt", return_value="system"),
              patch("services.core.chat_service.fading_steering", return_value=None),
              patch("services.core.chat_service._build_context_messages", return_value=messages),
              patch("services.core.chat_service.get_ollama_client", return_value=client),
              patch("services.core.chat_service._has_skill_task", return_value=True),
              patch("services.core.chat_service._check_grounded_answer", return_value=True) as factual,
              patch("services.core.chat_service._dialogue_verdict", return_value=False) as dialogue,
              patch("services.core.chat_service._retry_grounded_answer", return_value="Новый ответ") as retry):
            self.assertEqual(chat(question, 1, "synthetic-user"), "Новый ответ")
        factual.assert_called_once()
        dialogue.assert_called_once()
        retry.assert_called_once()

    def test_dialogue_verdict_uses_history_only_as_context(self):
        from services.core.chat_service import _dialogue_verdict
        client = MagicMock()
        client.chat.return_value = {"message": {"content": '{"acceptable": false}'}}
        history = [{"role": "user", "content": "Расскажи о дедушке"},
                   {"role": "assistant", "content": "Непроверенный ответ"}]
        self.assertFalse(_dialogue_verdict(client, "Как его звали?", "Я не знаю", "Его звали Сергей", history))
        request = client.chat.call_args.kwargs["messages"]
        self.assertIn("не являются свидетельствами", request[0]["content"])
        payload = json.loads(request[1]["content"])
        self.assertEqual(payload["recent_dialogue"], history)
        self.assertEqual(payload["evidence"], "Его звали Сергей")

    def test_emotional_fallback_keeps_retrieval_and_fact_verification(self):
        context = MagicMock()
        context.__enter__.return_value.get.return_value.availability_effective = 1.0
        context.__enter__.return_value.get.return_value.fading_policy_json = None
        analysis = MagicMock(safety_level="none", orientation="LO", emotional_only=True)
        question = "Мне жаль, что не успела тебе сказать, как сильно люблю и скучаю"
        messages = [{"role": "system", "content": "Отвечай естественно."},
                    {"role": "user", "content": question}]
        client = MagicMock()
        client.chat.return_value = {"message": {"content": "Я хорошо помню нашу встречу в Париже."}}
        with (patch("services.core.chat_service.SessionLocal", return_value=context),
              patch("services.core.chat_service.compute_state", return_value="ACTIVE"),
              patch("services.core.chat_service._load_chat_history", return_value=[]),
              patch("services.core.chat_service._previous_crisis_score", return_value=0),
              patch("services.core.chat_service.analyze_message", return_value=analysis),
              patch("services.core.chat_service.retrieve", return_value=RetrievalResult(memories=(), limitation=None)) as retrieve,
              patch("services.core.chat_service._load_source_text", return_value=None),
              patch("services.core.chat_service.build_system_prompt", return_value="system"),
              patch("services.core.chat_service.fading_steering", return_value=None),
              patch("services.core.chat_service._build_context_messages", return_value=messages),
              patch("services.core.chat_service.get_ollama_client", return_value=client),
              patch("services.core.chat_service._check_grounded_answer", return_value=False) as verify,
              patch("services.core.chat_service._retry_grounded_answer", return_value=None),
              patch("services.core.chat_service._generate_clarification", return_value="Сейчас не удалось подготовить ответ. Попробуй позже.")):
            result = chat(question, 1, "synthetic-user")
        retrieve.assert_called_once()
        verify.assert_called_once()
        self.assertEqual(result, "Сейчас не удалось подготовить ответ. Попробуй позже.")
        self.assertNotIn("Париже", result)
        self.assertNotIn("?", result)

if __name__ == "__main__":
    unittest.main()
