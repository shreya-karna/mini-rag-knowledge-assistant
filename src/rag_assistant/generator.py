import requests
from .models import RetrievedChunk

class OllamaGenerator:
    def __init__(self, model: str = 'llama3.2:3b', base_url: str = 'http://localhost:11434'):
        self.model, self.base_url = model, base_url.rstrip('/')

    def generate(self, question: str, chunks: list[RetrievedChunk], history: list[dict] | None = None) -> str:
        if not chunks:
            return 'I could not find relevant information in the uploaded documents.'
        context = '\n\n'.join('[Source ' + str(i) + ': ' + item.chunk.source + (', page ' + str(item.chunk.page) if item.chunk.page else '') + ']\n' + item.chunk.text for i, item in enumerate(chunks, 1))
        prompt = ('Use only the context below. If it does not answer the question, say so. Cite claims using source labels like [Source 1]. Do not invent citations.\n\nCONTEXT:\n' + context + '\n\nQUESTION:\n' + question)
        try:
            response = requests.post(self.base_url + '/api/chat', json={'model': self.model, 'messages': (history or [])[-6:] + [{'role':'user','content':prompt}], 'stream':False, 'options':{'temperature':0.1}}, timeout=120)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError('Cannot reach Ollama. Start Ollama and ensure the selected model is installed.') from exc
        return response.json().get('message', {}).get('content', 'The local model returned an empty response.')
