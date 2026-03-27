import streamlit as st
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


st.set_page_config(page_title="RAG Chatbot")
st.title("Chatbot Hỏi Đáp Tài Liệu")


@st.cache_resource
def load_rag_chain():
    DB_DIR = "chroma_db"

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    llm = ChatOllama(model="llama3.1", temperature=0)
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """Tôi không tìm thấy thông tin này"

Ngữ cảnh:
{context}"""),
        ("human", "{question}")
    ])
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return chain

try:
    rag_chain = load_rag_chain()
except Exception as e:
    st.error(f"Lỗi khởi tạo hệ thống: {e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Ô nhập tin nhắn
if prompt := st.chat_input("Nhập câu hỏi..."):
    # Hiện tin nhắn của user
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # AI suy nghĩ và trả lời trực tiếp
    with st.chat_message("assistant"):
        with st.spinner("Đang tìm kiếm câu trả lời trong tài liệu..."):
            try:
                answer = rag_chain.invoke(prompt)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Lỗi khi xử lý câu hỏi: {e}")