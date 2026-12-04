"""Streamlit front end for the local document question-answering workflow."""

import streamlit as st

from src.rag_assistant.document_loader import load_uploaded_file
from src.rag_assistant.pipeline import RAGPipeline


st.set_page_config(page_title='Mini RAG Assistant', page_icon='📚', layout='wide')
st.title('Mini RAG Knowledge Assistant')
st.write(
    'Upload a few documents, process them, and ask questions about their contents. '
    'The app shows the passages it used so you can check the answer.'
)

with st.sidebar:
    st.header('Documents and settings')
    model_name = st.text_input('Ollama model', value='llama3.2:3b')
    top_k = st.slider('Source passages to retrieve', min_value=1, max_value=8, value=4)
    uploads = st.file_uploader(
        'Choose PDF, TXT, or Markdown files',
        type=['pdf', 'txt', 'md'],
        accept_multiple_files=True,
    )

    if st.button('Process documents', type='primary', use_container_width=True):
        if not uploads:
            st.warning('Choose at least one file before processing.')
        else:
            try:
                documents = []
                for upload in uploads:
                    documents.extend(
                        load_uploaded_file(upload.name, upload.getvalue())
                    )

                if not documents:
                    st.warning('No readable text was found in those files.')
                else:
                    with st.spinner('Creating embeddings. The first run may take a little longer...'):
                        pipeline = RAGPipeline(model_name=model_name)
                        chunk_count = pipeline.add_documents(documents)

                    st.session_state.pipeline = pipeline
                    st.session_state.messages = []
                    st.session_state.history = []
                    st.success(
                        f'Processed {len(documents)} document sections into {chunk_count} chunks.'
                    )
            except Exception as exc:
                st.error(str(exc))

    if st.button('Clear conversation', use_container_width=True):
        st.session_state.messages = []
        st.session_state.history = []

if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'history' not in st.session_state:
    st.session_state.history = []

if 'pipeline' not in st.session_state:
    st.info('Start by uploading and processing a document in the sidebar.')
else:
    pipeline = st.session_state.pipeline
    st.caption(
        f'{pipeline.document_count} document sections · {pipeline.chunk_count} searchable chunks'
    )

for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        if message.get('sources'):
            with st.expander('See the passages used for this answer'):
                for source in message['sources']:
                    st.markdown(
                        f"**{source['label']}** · similarity {source['score']:.3f}"
                    )
                    st.write(source['text'])

question = st.chat_input('Ask something about your documents...')
if question:
    st.session_state.messages.append({'role': 'user', 'content': question})
    with st.chat_message('user'):
        st.markdown(question)

    if 'pipeline' not in st.session_state:
        st.warning('Process a document before asking a question.')
    else:
        with st.chat_message('assistant'):
            with st.spinner('Searching the documents and generating an answer...'):
                try:
                    answer, results = st.session_state.pipeline.ask(
                        question,
                        top_k=top_k,
                        history=st.session_state.history,
                    )
                    st.markdown(answer)

                    sources = []
                    if results:
                        with st.expander('See the passages used for this answer'):
                            for rank, item in enumerate(results, start=1):
                                location = item.chunk.source
                                if item.chunk.page is not None:
                                    location += f', page {item.chunk.page}'
                                label = f'[{rank}] {location}'
                                st.markdown(
                                    f'**{label}** · similarity {item.score:.3f}'
                                )
                                st.write(item.chunk.text)
                                sources.append({
                                    'label': label,
                                    'score': item.score,
                                    'text': item.chunk.text,
                                })

                    st.session_state.messages.append({
                        'role': 'assistant',
                        'content': answer,
                        'sources': sources,
                    })
                    st.session_state.history.extend([
                        {'role': 'user', 'content': question},
                        {'role': 'assistant', 'content': answer},
                    ])
                except Exception as exc:
                    st.error(str(exc))