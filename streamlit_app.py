"""
Zyro Dynamics HR Help Desk — Streamlit Chatbot
Deploy at: https://share.streamlit.io

Repo structure:
  app.py             ← this file
  requirements.txt
  hr_docs/           ← place all 11 Zyro Dynamics HR PDFs here
"""

import os
import glob
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Zyro Dynamics HR Assistant",
    page_icon="🤖",
    layout="centered",
)

PDF_DIR = "hr_docs"

REFUSAL = (
    "I can only answer HR-related questions from Zyro Dynamics policy documents."
)


# ── RAG pipeline (cached) ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="📚 Loading HR policy documents...")
def build_pipeline():
    pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    if not pdf_files:
        st.error(f"No PDFs found in `{PDF_DIR}/`. Add the 11 HR policy PDFs.")
        st.stop()

    # Load
    docs = []
    for f in pdf_files:
        docs.extend(PyPDFLoader(f).load())

    # Chunk
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).split_documents(docs)

    # Embed + index
    emb = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vs = FAISS.from_documents(chunks, emb)
    retriever = vs.as_retriever(
        search_type="mmr", search_kwargs={"k": 4, "fetch_k": 10}
    )

    # LLM
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1, max_tokens=512)

    # Out-of-scope classifier
    clf_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Classify the question. Reply ONLY 'YES' if it is about internal company "
         "HR policy (leave, salary, WFH, performance, benefits, POSH, onboarding, "
         "IT security, travel expenses, code of conduct, probation). "
         "Reply 'NO' if it asks about external companies, job applications, "
         "company financials, product features, or anything unrelated to HR."),
        ("human", "{question}"),
    ])
    classifier = clf_prompt | llm | StrOutputParser()

    # RAG chain
    rag_prompt = ChatPromptTemplate.from_template("""\
You are an HR Assistant for Zyro Dynamics.
Answer ONLY from the provided context. Be concise and cite the policy name.
If not found in context, say you cannot find that information and suggest contacting HR.

Context:
{context}

Question: {question}

Answer:""")

    def fmt(docs):
        return "\n\n".join(d.page_content for d in docs)

    rag_chain = (
        {"context": retriever | fmt, "question": RunnablePassthrough()}
        | rag_prompt | llm | StrOutputParser()
    )

    return classifier, rag_chain


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    groq_key = st.text_input(
        "GROQ API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Free key at https://console.groq.com",
    )
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    st.divider()
    st.markdown("### 📁 HR Policy Documents")
    for doc in [
        "Company Profile", "Employee Handbook", "Leave Policy",
        "Work From Home Policy", "Code of Conduct",
        "Performance Review Policy", "Compensation & Benefits",
        "IT & Data Security Policy", "POSH Policy",
        "Onboarding & Separation Policy", "Travel & Expense Policy",
    ]:
        st.markdown(f"• {doc}")

    st.divider()
    st.caption("Built with LangChain · Groq · FAISS · Streamlit")


# ── Main ──────────────────────────────────────────────────────────────────────
st.title("🤖 Zyro Dynamics HR Help Desk")
st.caption("Powered by RAG · Ask any HR policy question")
st.divider()

if not os.getenv("GROQ_API_KEY"):
    st.warning("⚠️ Enter your GROQ API Key in the sidebar to start.")
    st.stop()

classifier, rag_chain = build_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": (
            "👋 Hi! I'm **Zyro Bot**, your HR Help Desk assistant.\n\n"
            "Ask me about leave policies, WFH, compensation, performance reviews, "
            "code of conduct, travel expenses, and more!"
        ),
    }]

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
if prompt := st.chat_input("Ask an HR question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching HR policies..."):
            clf = classifier.invoke({"question": prompt}).strip().upper()
            answer = REFUSAL if not clf.startswith("YES") else rag_chain.invoke(prompt)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
