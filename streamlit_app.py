import streamlit as st
from src.rag_assistant.document_loader import load_uploaded_file
from src.rag_assistant.pipeline import RAGPipeline

st.set_page_config(page_title='Mini RAG Assistant', page_icon='📚', layout='wide')
st.title('📚 Mini RAG Knowledge Assistant')
st.caption('Ask questions about your documents with semantic retrieval and a local language model.')

with st.sidebar:
    st.header('Workspace')
    model = st.text_input('Ollama model', value='llama3.2:3b')
    top_k = st.slider('Number of source passages', 1, 8, 4)
    uploads = st.file_uploader('Upload PDF, TXT, or Markdown', type=['pdf', 'txt', 'md'], accept_multiple_files=True)
    if st.button('Process documents', type='primary', use_container_width=True):
        if not uploads:
            st.warning('Upload at least one document first.')
        else:
            try:
                docs = []
                for upload in uploads:
                    docs.extend(load_uploaded_file(upload.name, upload.getvalue()))
                pipeline = RAGPipeline(model)
                count = pipeline.add_documents(docs)
                st.session_state.pipeline = pipeline
                st.session_state.messages = []
                st.session_state.history = []
                st.success(f'Indexed {len(docs)} documents/pages into {count} chunks.')
            except Exception as exc:
                st.error(str(exc))
    if st.button('Clear chat'):
        st.session_state.messages = []
        st.session_state.history = []

if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'history' not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])
        if msg.get('sources'):
            with st.expander('Retrieved source passages'):
                for source in msg['sources']:
                    st.markdown(f"**{source['label']}** · similarity {source['score']:.3f}")
                    st.write(source['text'])

question = st.chat_input('Ask a question about your uploaded documents...')
if question:
    st.session_state.messages.append({'role':'user','content':question})
    with st.chat_message('user'):
        st.markdown(question)
    if 'pipeline' not in st.session_state:
        st.info('Upload and process documents in the sidebar before asking a question.')
    else:
        with st.chat_message('assistant'):
            with st.spinner('Retrieving evidence and generating a local answer...'):
                try:
                    answer, results = st.session_state.pipeline.ask(question, top_k, st.session_state.history)
                    st.markdown(answer)
                    sources = []
                    if results:
                        with st.expander('Retrieved source passages'):
                            for i, item in enumerate(results, 1):
                                label = item.chunk.source + (f', page {item.chunk.page}' if item.chunk.page else '')
                                st.markdown(f'**[{i}] {label}** · similarity {item.score:.3f}')
                                st.write(item.chunk.text)
                                sources.append({'label':f'[{i}] {label}', 'score':item.score, 'text':item.chunk.text})
                    st.session_state.messages.append({'role':'assistant','content':answer,'sources':sources})
                    st.session_state.history.extend([{'role':'user','content':question},{'role':'assistant','content':answer}])
                except Exception as exc:
                    st.error(str(exc))
