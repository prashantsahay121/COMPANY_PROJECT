import streamlit as st
from graph import graph

st.set_page_config(page_title="RAG AI Assistant", page_icon="⚡", layout="wide")

st.markdown("""
    <style>
    /* Background and Main Container */
    .stApp {
        background-color: #f8f9fa;
    }
    
    /* Clean Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e0e0e0;
    }

    /* Message Bubbles */
    .stChatMessage {
        border-radius: 15px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #f0f0f0;
    }

    /* Custom Header Styling */
    .main-header {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 2.5rem;
        background: -webkit-linear-gradient(#1e3c72, #2a5298);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }

    .status-tag {
        display: inline-block;
        padding: 2px 10px;
        background: #e1f5fe;
        color: #01579b;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)


with st.sidebar:
    st.title("Settings")
    st.info("System: Hybrid RAG Engine Active")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


st.markdown('<h1 class="main-header">Nexus AI</h1>', unsafe_allow_html=True)
st.markdown('<span class="status-tag">● Powered by LangGraph</span>', unsafe_allow_html=True)


if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your RAG-powered assistant. How can I help you today?"}
    ]


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("Type your message here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        with st.spinner("Analyzing data..."):
            try:
                result = graph.invoke({"query": prompt})
                full_response = result.get("response", "No response generated.")
                response_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error("Something went wrong with the graph invocation.")