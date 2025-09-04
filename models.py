"""Interfaces for large language models.

Exports
    HFModel -- interface for large language models from HuggingFace
    OpenAIModel -- interface for large language models from OpenAI
"""


from abc import ABC, abstractmethod
import json
import sys
from time import sleep

from openai import OpenAI, OpenAIError
from requests.exceptions import RequestException


class _LLM(ABC):
    """Abstract base class for large language model interfaces.

    Public methods
        request -- make requests to the model
    """

    def __init__(self, name, token):
        """Abstract base class for large language model interfaces.

        Parameters
            name -- name of the model associated with the instance
            token -- token used to authenticate connection to model
        """
        self.name = name
        self.token = token

    def __str__(self):
        return f'{self.name} (from {type(self).__name__.removesuffix('Model')})'

    @abstractmethod
    def request(self, prompts, out_file):
        """Make requests to the model.

        Parameters
            prompts -- generator that yields prompts for the model
            out_file -- path to the file to which to write completions
        """
        pass


class HFModel(_LLM):
    """Interface for large language models from HuggingFace.

    Public methods
        request -- make requests to the model
    """

    def __init__(self, name, token):
        """Interface for large language models from HuggingFace.

        Parameters
            name -- name of the model associated with the instance
            token -- token used to authenticate connection to model
        """
        # Expensive and only sometimes necessary
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

        super().__init__(name, token)
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
            tokenizer = AutoTokenizer.from_pretrained(name, token=token, padding_side='left')
            model = AutoModelForCausalLM.from_pretrained(
                name, quantization_config=quantization_config, device_map='auto', token=token)
            self.pipe = pipeline(task='text-generation', model=model, tokenizer=tokenizer)
            self.pipe.tokenizer.pad_token_id = model.config.eos_token_id[0]
        except (OSError, RequestException) as e:
            print(f'{type(e).__name__}:', e, file=sys.stderr)

    def request(self, prompts, out_file, batch_size):
        """Make requests to the model.

        Parameters
            prompts -- generator that yields prompts for the model
            out_file -- path to the file to which to write completions
        """
        with open(out_file, 'a') as f:
            print(*(out[0]['generated_text'][-1]['content']
                    for out in self.pipe(prompts, batch_size=batch_size)), file=f)


class OpenAIModel(_LLM):
    """Interface for large language models from OpenAI.

    Public methods
        request -- make requests to the model
    """

    def __init__(self, name, token):
        """Interface for large language models from OpenAI.

        Parameters
            name -- name of the model associated with the instance
            token -- token used to authenticate connection to model
        """
        super().__init__(name, token)
        try:
            self.client = OpenAI(api_key=token)
        except OpenAIError as e:
            print(f'{type(e).__name__}:', e, file=sys.stderr)

    def request(self, prompts, out_file):
        """Make requests to the model.

        Parameters
            prompts -- generator that yields prompts for the model
            out_file -- path to the file to which to write completions
        """
        with open(out_file.with_suffix('.jsonl'), 'a') as f:
            print(*(json.dumps({
                'custom_id': f'request-{i}',
                'method': 'POST',
                'url': '/v1/responses',
                'body': {'model': self.name, 'input': p}})
            for i, p in enumerate(prompts)), sep='\n', file=f)

        batch_file = self.client.files.create(
            file=open(out_file.with_suffix('.jsonl'), 'rb'), purpose='batch')
        batch_job = self.client.batches.create(
            input_file_id=batch_file.id, endpoint='/v1/responses', completion_window='24h')
        running = ['validating', 'in_progress', 'finalizing', 'cancelling']
        while self.client.batches.retrieve(batch_job.id).status in running: sleep(30)

        with open(out_file, 'w') as f:
            print(*(json.loads(l)['response']['body']['output'][0]['content'][0]['text']
                for l in self.client.files.content(batch_job.output_file_id).text.splitlines()),
                file=f)


__all__ = ['HFModel', 'OpenAIModel']
