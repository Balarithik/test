from unittest.mock import MagicMock, patch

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
            max_new_tokens=64,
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

    @patch('llm.llm._get_pipeline')
    def test_generation_uses_output_budget_within_model_context(self, get_pipeline):
        tokenizer = MagicMock()
        tokenizer.eos_token_id = 0
        input_ids = MagicMock()
        input_ids.shape = (1, 768)
        encoded_inputs = MagicMock()
        encoded_inputs.to.return_value = {'input_ids': input_ids}
        tokenizer.return_value = encoded_inputs
        tokenizer.batch_decode.return_value = ['Generated answer']

        generated_tokens = MagicMock()
        generated_tokens.__getitem__.return_value = 'completion tokens'
        model = MagicMock()
        model.config.n_positions = 1024
        model.generate.return_value = generated_tokens
        pipe = MagicMock()
        pipe.tokenizer = tokenizer
        pipe.model = model
        pipe.device = 'cpu'
        get_pipeline.return_value = pipe

        result = LLM().generate_text('A question')

        tokenizer.assert_called_once_with(
            'A question',
            return_tensors='pt',
            truncation=True,
            max_length=960,
        )
        model.generate.assert_called_once_with(
            input_ids=input_ids,
            max_new_tokens=64,
            max_time=60.0,
            num_return_sequences=1,
            pad_token_id=0,
        )
        tokenizer.batch_decode.assert_called_once_with(
            'completion tokens',
            skip_special_tokens=True,
        )
        self.assertEqual(result, [{'generated_text': 'A questionGenerated answer'}])
