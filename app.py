import streamlit as st
from rag_utils import answer_question

st.set_page_config(
    page_title="Advanced PDF RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("Advanced PDF RAG Chatbot")

with st.sidebar:
    st.header("Settings")
    if st.button("Clear Chat History"):
        st.session_state.history = []
        st.rerun()

if "history" not in st.session_state:
    st.session_state.history = []

for role, message in st.session_state.history:
    with st.chat_message(role):
        st.markdown(message)

if query := st.chat_input("Ask a question about your PDFs"):

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):

            result = answer_question(query)

            answer = result["answer"]
            found = result["found"]

            st.markdown(answer)

            # ✅ Only show sources if REAL answer exists
            if found:
                st.markdown("### 📄 Sources Used")
                for s in result["sources"]:
                    st.markdown(f"- {s}")

                with st.expander("🔍 View Retrieved Chunks"):
                    for i, c in enumerate(result["raw_chunks"]):
                        st.markdown(f"**Chunk {i+1}:**")
                        st.write(c["text"][:300] + "...")

    st.session_state.history.append(("user", query))
    st.session_state.history.append(("assistant", answer))

    if len(st.session_state.history) > 20:
        st.session_state.history = st.session_state.history[-20:]