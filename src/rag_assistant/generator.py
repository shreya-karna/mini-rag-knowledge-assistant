"""Ask a locally running Ollama model to answer from retrieved passages."""

import requests

from .models import RetrievedChunk


class OllamaGenerator:
    """A small client for Ollama's non-streaming chat endpoint."""

    def __init__(
        self,
        model: str = 'llama3.2:3b',
        base_url: str = 'http://localhost:11434',
    ):
        self.model = model
        self.base_url = base_url.rstrip('/')

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: list[dict] | None = None,
    ) -> str:
        """Build a grounded prompt and return the model's response."""
        if not chunks:
            return 'I could not find relevant information in the uploaded documents.'

        source_sections = []
        for number, item in enumerate(chunks, start=1):
            location = item.chunk.source
            if item.chunk.page is not None:
                location += f', page {item.chunk.page}'
            source_sections.append(
                f'[Source {number}: {location}]\n{item.chunk.text}'
            )

        context = '\n\n'.join(source_sections)
        prompt = (
            'Answer using only the context below. If the context does not contain '
            'the answer, say that you cannot find it in these documents. Cite '
            'supporting claims with labels such as [Source 1]. Do not make up sources.'
            f'\n\nCONTEXT:\n{context}'
            f'\n\nQUESTION:\n{question}'
        )

        # Keep a short window of earlier turns so follow-up questions make sense.
        messages = (history or [])[-6:] + [
            {'role': 'user', 'content': prompt}
        ]

        try:
            response = requests.post(
                f'{self.base_url}/api/chat',
                json={
                    'model': self.model,
                    'messages': messages,
                    'stream': False,
                    'options': {'temperature': 0.1},
                },
                timeout=120,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                'Cannot reach Ollama. Start Ollama and check that the selected model is installed.'
            ) from exc

        data = response.json()
        return data.get('message', {}).get(
            'content', 'The local model returned an empty response.'
        )