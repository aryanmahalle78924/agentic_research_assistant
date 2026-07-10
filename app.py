import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()

from google import genai
from google.genai import types
from vector_store import extract_text, chunk_text, embed_chunks
from tools import build_tools

st.set_page_config(page_title="Agentic Research Assistant", layout="wide")


@st.cache_resource
def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        st.error("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        st.stop()
    return genai.Client(api_key=api_key)


client = get_client()

if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "history" not in st.session_state:
    st.session_state.history = []

st.title("🔎 Agentic Research Assistant")
st.caption(
    "Upload documents (contracts, technical docs, papers) and ask questions. "
    "The agent decides whether to search your documents, search the web, or do a calculation."
)

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if uploaded and st.button("Process documents"):
        with st.spinner("Extracting and embedding..."):
            new_chunks = []
            for f in uploaded:
                text = extract_text(f.read())
                new_chunks.extend(chunk_text(text, source=f.name))
            new_chunks = embed_chunks(client, new_chunks)
            st.session_state.chunks.extend(new_chunks)
        st.success(f"Indexed {len(new_chunks)} chunks from {len(uploaded)} file(s).")

    if st.session_state.chunks:
        sources = sorted(set(c["source"] for c in st.session_state.chunks))
        st.write("**Indexed documents:**")
        for s in sources:
            st.write(f"- {s}")
        if st.button("Clear documents"):
            st.session_state.chunks = []
            st.rerun()
    else:
        st.info("No documents indexed yet. Try the sample PDFs in sample_docs/.")

st.write("Example questions:")
examples = [
    "What's the annual fee in the license agreement, and what's that per quarter?",
    "What happens if the API rate limit is exceeded?",
    "What's the latest version of Python?",
]
cols = st.columns(len(examples))
clicked = None
for col, ex in zip(cols, examples):
    if col.button(ex):
        clicked = ex

question = st.text_input("Your question", value=clicked or "")

if st.button("Ask", type="primary") and question:
    tools = build_tools(client, st.session_state.chunks)
    with st.spinner("Thinking..."):
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=question,
            config=types.GenerateContentConfig(
                tools=tools,
                system_instruction=(
                    "You are a research assistant. Decide which tool(s) to use "
                    "based on the question: search_documents for anything that "
                    "might be in the user's uploaded files, web_search for general "
                    "or current information, calculate for arithmetic. Answer in "
                    "plain prose, and mention which source(s) you used."
                ),
            ),
        )
    st.session_state.history.append((question, response.text))

for q, a in reversed(st.session_state.history):
    st.subheader(f"Q: {q}")
    st.write(a)
    st.divider()
