import json
import unittest
from unittest.mock import MagicMock, patch
from services.core.chat_service import _focus_retry_evidence, _select_profile_lines, _semantic_profile_scores, prepare_search_query


def row(field, answer):
    return json.dumps({'field_id': field, 'question': 'Биография', 'answer': answer}, ensure_ascii=False)


class GeneralContextRetrievalTests(unittest.TestCase):
    def test_followup_ranks_across_multiple_profiles_and_topics(self):
        cases = [
            ('Расскажи о дедушке', 'Он жил в другом городе?', 'Как его звали?',
             'Дедушку звали Сергей.', 'Подруга Мария любила рисовать.', 'Сергей'),
            ('Расскажи о собаке', 'А что с ней было?', 'Как её звали?',
             'Собаку звали Белка.', 'Бабушку звали Нина.', 'Белка'),
            ('Расскажи о фотографии', 'Когда ты увлёкся этим?', 'Как это началось?',
             'Фотографией увлёкся ещё в школе.', 'В школе занимался музыкой.', 'Фотографией'),
        ]
        for first, second, current, expected, other, marker in cases:
            with self.subTest(topic=first):
                history = [{'role': 'user', 'content': first},
                           {'role': 'assistant', 'content': 'Сочинённый факт: Марс.'},
                           {'role': 'user', 'content': second}]
                query = prepare_search_query(current, history)
                self.assertIn(first, query)
                self.assertNotIn('Марс', query)
                lines = [row('profile.other', other), row('profile.subject', expected)]
                selected, _ = _select_profile_lines(lines, max(map(len, lines)) + 2, current, history, query)
                self.assertIn(marker, '\n'.join(selected))

    def test_retry_keeps_attribution_and_following_sentence(self):
        evidence = 'Анкета [biography]: Его друг — врач. Он работал в сельской больнице.\nАнкета [style]: говорит кратко.'
        result = _focus_retry_evidence('Кем работал друг?', evidence)
        self.assertIn('Его друг — врач.', result)
        self.assertIn('Он работал в сельской больнице.', result)
        self.assertIn('Анкета [biography]', result)

    def test_semantic_ranking_matches_paraphrases_for_different_profiles(self):
        cases = [('Кем он трудился?', 'Он работал врачом.', 'Он любил море.'),
                 ('Как звали питомца?', 'Собаку звали Белка.', 'Жена жила в городе.'),
                 ('Как проводил отпуск?', 'Летом плавал в море.', 'Работал на заводе.')]
        for question, relevant, unrelated in cases:
            lines = [row('other', unrelated), row('relevant', relevant)]
            client = MagicMock()
            client.embed.return_value = {'embeddings': [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]}
            with patch('services.core.chat_service.get_ollama_client', return_value=client):
                scores = _semantic_profile_scores(lines, question)
            selected, _ = _select_profile_lines(lines, max(map(len, lines)) + 1, question, [], semantic_scores=scores)
            self.assertIn(lines[1], selected)

    def test_semantic_failure_falls_back_to_lexical(self):
        client = MagicMock()
        client.embed.side_effect = ConnectionError('synthetic')
        lines = [row('profile', 'Его друг работал врачом.')]
        with patch('services.core.chat_service.get_ollama_client', return_value=client):
            self.assertEqual(_semantic_profile_scores(lines, 'Кем работал друг?'), {})
        selected, _ = _select_profile_lines(lines, 1000, 'Кем работал друг?', [], semantic_scores={})
        self.assertIn(lines[0], selected)

    def test_unrelated_shared_prefix_does_not_create_kinship_fact(self):
        from services.core.chat_service import _profile_terms
        self.assertNotIn('родство_отец', _profile_terms('папоротник'))
        self.assertNotIn('родство_брат', _profile_terms('братство'))

    def test_fact_audit_passes_whole_answer_as_context_for_each_claim(self):
        from services.core.chat_service import _audit_grounded_answer
        client = MagicMock()
        client.chat.return_value = {'message': {'content': '{"supported": true}'}}
        answer = 'Мой друг работал врачом. Он жил в деревне.'
        self.assertTrue(_audit_grounded_answer(client, 'Расскажи о друге', answer,
                                               'Его друг был врачом и жил в деревне.'))
        for call in client.chat.call_args_list:
            request = json.loads(call.kwargs['messages'][1]['content'])
            self.assertEqual(request['answer_context'], answer)
            self.assertIn('ответ', call.kwargs['messages'][0]['content'])

    def test_fact_audit_checks_negative_assertions(self):
        from services.core.chat_service import _grounding_verdict
        client = MagicMock()
        client.chat.return_value = {'message': {'content': '{"supported": false}'}}
        self.assertFalse(_grounding_verdict(client, 'Чем увлекался?', 'Я не рисовал.', 'Он любил рисовать.'))
        prompt = client.chat.call_args.kwargs['messages'][0]['content']
        self.assertIn('Отрицания', prompt)

if __name__ == '__main__':
    unittest.main()
