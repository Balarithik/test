from unittest.mock import patch

from django.test import TestCase
from llm.llm import LLM, _get_pipeline


class HomeViewTests(TestCase):
    @patch('core.views.LLM')
    def test_get_home_displays_default_response_without_loading_model(self, llm_class):
        response = self.client.get('/')

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'HI, How can I help you?')
        llm_class.assert_not_called()

    @patch('core.views.LLM')
    def test_post_home_displays_generated_response(self, llm_class):
        llm_class.return_value.generate_text.return_value = [
            {'generated_text': 'Generated answer'}
        ]

        response = self.client.post('/', {'message': 'A question'})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Generated answer')
        llm_class.return_value.generate_text.assert_called_once_with(
            prompt='A question',
            max_new_tokens=150,
            num_return_sequences=1,
        )


class LLMPipelineTests(TestCase):
    @patch('llm.llm.pipeline')
    def test_pipeline_is_loaded_once_and_reused(self, pipeline_factory):
        _get_pipeline.cache_clear()
        self.addCleanup(_get_pipeline.cache_clear)
        loaded_pipeline = object()
        pipeline_factory.return_value = loaded_pipeline

        self.assertIs(LLM().pipe, loaded_pipeline)
        self.assertIs(LLM().pipe, loaded_pipeline)
        pipeline_factory.assert_called_once_with(
            'text-generation',
            model='openai-community/gpt2',
        )
