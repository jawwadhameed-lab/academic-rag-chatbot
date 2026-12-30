# This is a FastAPI backend combined with a Streamlit frontend for a chatbot using LangChain and Groq LLM.
# You should have a config.json file in the same directory with your GROQ_API_KEY.
# Make sure to install all required packages:
# pip install requirements.txt and the requirements.txt should include:
# fastapi, uvicorn, pydantic, streamlit, langchain, langchain-huggingface, langchain-chroma, langchain-groq, fpdf
# To run the project:
# - Run streamlit: streamlit run main.py

import os
import json
import re
import math
import streamlit as st
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from PyPDF2 import PdfReader
from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from fpdf import FPDF
from datetime import datetime


def remove_emojis(text):
    emoji_pattern = re.compile(
        "["
        "\U0001f600-\U0001f64f"  # emoticons
        "\U0001f300-\U0001f5ff"  # symbols & pictographs
        "\U0001f680-\U0001f6ff"  # transport & map symbols
        "\U0001f1e0-\U0001f1ff"  # flags (iOS)
        "\U00002500-\U00002bef"  # chinese char
        "\U00002702-\U000027b0"
        "\U00002702-\U000027b0"
        "\U000024c2-\U0001f251"
        "\U0001f926-\U0001f937"
        "\U00010000-\U0010ffff"
        "\u2640-\u2642"
        "\u2600-\u2b55"
        "\u200d"
        "\u23cf"
        "\u23e9"
        "\u231a"
        "\ufe0f"  # dingbats
        "\u3030"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub(r"", text)


working_dir = os.path.dirname(os.path.realpath(__file__))

try:
    with open(os.path.join(working_dir, "config.json"), "r", encoding="utf-8") as config_file:
        config_data = json.load(config_file)
    GROQ_API_KEY = config_data["GROQ_API_KEY"]
except (FileNotFoundError, KeyError, json.JSONDecodeError):
    try:
        GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
    except Exception:
        GROQ_API_KEY = ""

os.environ["GROQ_API_KEY"] = GROQ_API_KEY

# FastAPI app and Pydantic model for API input
app = FastAPI()


class MessageRequest(BaseModel):
    message: str


# FastAPI route for chatbot
@app.post("/chat")
async def chatbot(request: MessageRequest):
    message = request.message

    # Setup vectorstore (same as Streamlit code)
    vectorstore = setup_vectorstore()

    # Setup the conversational chain (same as Streamlit code)
    conversational_chain = chat_chain(vectorstore)

    # Check for sensitive topics
    if contains_sensitive_topics(message):
        response = "It seems you may be asking questions outside my context, please ask questions related to IQRA UNIVERSITY only."
    else:
        # Get response from the conversational chain
        try:
            response = conversational_chain({"question": message})["answer"]
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"The chatbot service is unavailable: {exc}",
            ) from exc

    return {"response": response}


# Default prompts
DEFAULT_SYSTEM_PROMPT = """You are an assistant for IQRA University. Answer the current question directly, in clear and concise language. Use only facts supported by the provided university source excerpts. Do not invent university policies, dates, fees, or requirements. If the excerpts do not answer the question, explicitly say that the available documents do not specify the answer; do not use a repeated generic apology. Keep the answer distinct and relevant to the user's exact question."""

DEFAULT_NEGATIVE_PROMPT = """"""


def contains_sensitive_topics(question):
    sensitive_keywords = []

    question_lower = question.lower()
    return any(keyword in question_lower for keyword in sensitive_keywords)


class UniversityDocumentRetriever(BaseRetriever):
    documents: list[Document]
    k: int = 4

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        query_terms = _search_terms(query)
        if not query_terms:
            return []

        tokenized = [_search_terms(doc.page_content) for doc in self.documents]
        doc_frequency = {
            term: sum(term in terms for terms in tokenized)
            for term in query_terms
        }
        average_length = max(1, sum(map(len, tokenized)) / max(1, len(tokenized)))
        scored_documents = []

        for document, terms in zip(self.documents, tokenized):
            length = len(terms)
            score = 0.0
            for term in query_terms:
                frequency = terms.count(term)
                if not frequency:
                    continue
                inverse_frequency = math.log1p(
                    (len(tokenized) - doc_frequency[term] + 0.5)
                    / (doc_frequency[term] + 0.5)
                )
                score += inverse_frequency * (
                    frequency * 2.2
                    / (frequency + 1.2 * (0.25 + 0.75 * length / average_length))
                )
            if score > 0:
                scored_documents.append((score, document))

        scored_documents.sort(key=lambda item: item[0], reverse=True)
        return [document for _, document in scored_documents[: self.k]]


def _search_terms(text: str) -> list[str]:
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of",
        "on", "or", "the", "this", "to", "was", "what", "when", "where",
        "which", "who", "why", "with", "you", "your", "university",
        "allowed", "permissible", "permitted",
    }
    terms = re.findall(r"[a-z0-9]+", text.lower())
    terms = [term for term in terms if term not in stop_words]
    expanded = set(terms)
    for term in terms:
        if term in {"short", "shorts", "jeans", "trouser", "trousers", "clothes", "clothing", "attire", "dress"}:
            expanded.update({"dress", "code", "policy", "attire", "appearance", "standards", "clothing"})
    return sorted(expanded)


@st.cache_resource
def setup_vectorstore():
    data_directory = os.path.join(working_dir, "data")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=180)
    chunks = []

    if os.path.isdir(data_directory):
        for filename in sorted(os.listdir(data_directory)):
            file_path = os.path.join(data_directory, filename)
            try:
                if filename.lower().endswith(".pdf"):
                    text = "\n".join(
                        page.extract_text() or "" for page in PdfReader(file_path).pages
                    )
                elif filename.lower().endswith((".md", ".txt")):
                    with open(file_path, "r", encoding="utf-8") as source_file:
                        text = source_file.read()
                else:
                    continue
                if not text.strip():
                    text = os.path.splitext(filename)[0].replace("_", " ").replace("-", " ")
                if text.strip():
                    chunks.extend(
                        splitter.split_documents(
                            [Document(page_content=text, metadata={"source": filename})]
                        )
                    )
            except Exception as exc:
                print(f"Skipping unreadable knowledge file {filename}: {exc}")

    return UniversityDocumentRetriever(documents=chunks, k=4)


def chat_chain(
    vectorstore,
    system_prompt=DEFAULT_SYSTEM_PROMPT,
    negative_prompt=DEFAULT_NEGATIVE_PROMPT,
):
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_tokens=1024,  # Forces Groq to only reserve 1024 tokens for the answer
    )

    # Create a combined prompt template
    prompt_template = f"""{system_prompt}

{negative_prompt}

Answer the user's exact question using the relevant source excerpts below. Do not
repeat a generic apology. If the excerpts contain the answer, state it clearly and
briefly. If they do not contain the answer, say that the available university
documents do not specify it and suggest contacting the relevant university office.

Source excerpts:
{{context}}

Recent chat history (use only to resolve references in the current question):
{{chat_history}}

Current question: {{question}}

Answer:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "chat_history", "question"],
    )

    # Keep the latest exchange for follow-up questions.
    memory = ConversationBufferWindowMemory(
        k=1,  # Remembers last 3 interactions
        output_key="answer",
        memory_key="chat_history",
        return_messages=True,
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore,
        chain_type="stuff",
        memory=memory,
        verbose=True,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": prompt},
    )

    return chain


st.set_page_config(
    page_title="Chat with IQRA UNIVERSITY's Chatbot",
    page_icon="🧠",
    layout="wide",  # Changed to wide layout to accommodate sidebar
)

# Custom CSS for sidebar styling
st.markdown(
    """
    <style>
    div.css-textbarboxtype {
        background-color: #EEEEEE;
        border: 1px solid #DCDCDC;
        padding: 20px 20px 20px 70px;
        padding: 5% 5% 5% 10%;
        border-radius: 10px;
    }
    
    /* Justify text for Purpose section */
    div.css-textbarboxtype:nth-of-type(3) {
        text-align: justify;
        text-justify: inter-word;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.title("About Bot")

    # About Section
    st.markdown("## Description")
    st.markdown(
        """
        <div class="css-textbarboxtype">
            An AI-powered chatbot designed to provide answers related to IQRA UNIVERSITY.
        </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("## Goals")
    st.markdown(
        """
        <div class="css-textbarboxtype">
            - Student Support<br>
            - Admissions Guidance<br>
            - Academic Information<br>
            - Campus Services<br>
            - Program Details<br>
            - Accessibility<br>
        </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("## Purpose")
    st.markdown(
        """
        <div class="css-textbarboxtype">
            Designed as a seamless, user-friendly entry point to IQRA UNIVERSITY's support system, this chatbot helps students and prospective students easily access accurate information without confusion or hesitation. Whether users have questions about admissions, academic programs, campus facilities, student services, or general assistance, the chatbot provides clear explanations, reliable guidance, and context-aware responses powered by IQRA UNIVERSITY's verified knowledge base. By simplifying interactions and delivering timely, trustworthy answers, it enhances user experience and smoothly connects them to human advisors whenever needed.
        </div>
    """,
        unsafe_allow_html=True,
    )

    # Values
    st.markdown("## Our Values")
    st.markdown(
        """
        <div class="css-textbarboxtype">
            - Student-Centered<br>
            - Accessibility<br>
            - Accuracy<br>
            - Transparency<br>
            - Professionalism<br>
            - Inclusivity<br>
            - Excellence<br>
            - Support<br>
            - Integrity<br>
            - Continuous Improvement<br>
        </div>
    """,
        unsafe_allow_html=True,
    )

    # Chat History Section
    st.markdown("---")
    st.markdown("## Chat History")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history previews
    for idx, message in enumerate(st.session_state.chat_history):
        if message["role"] == "user":
            if st.button(
                f"Chat {idx//2 + 1}: {message['content'][:30]}...", key=f"history_{idx}"
            ):
                # Load this conversation
                st.session_state.selected_chat = idx // 2

    # PDF Export Button
    st.markdown("---")
    if st.button("Export Chat to PDF"):
        if len(st.session_state.chat_history) > 0:
            try:
                # Create PDF
                pdf = FPDF()
                pdf.add_page()

                # Use Arial Unicode MS font
                pdf.set_font("Arial", "", 10)

                # PDF Header
                pdf.set_font("Arial", "B", 16)
                pdf.cell(
                    0,
                    10,
                    "IQRA UNIVERSITY Chatbot - Conversation History",
                    ln=True,
                    align="C",
                )
                pdf.set_font("Arial", "", 12)
                pdf.cell(
                    0,
                    10,
                    f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    ln=True,
                    align="C",
                )
                pdf.ln(10)

                # Add conversation
                pdf.set_font("Arial", "", 10)
                for message in st.session_state.chat_history:
                    # Role header
                    pdf.set_font("Arial", "B", 10)
                    pdf.cell(0, 10, message["role"].capitalize(), ln=True)
                    # Message content
                    pdf.set_font("Arial", "", 10)
                    pdf.multi_cell(0, 10, remove_emojis(message["content"]))
                    pdf.ln(5)

                # Save PDF
                filename = (
                    f"mental_health_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                )
                pdf.output(filename)

                # Create download button
                with open(filename, "rb") as f:
                    st.download_button(
                        label="Download PDF",
                        data=f,
                        file_name=filename,
                        mime="application/pdf",
                    )

                # Clean up the file
                os.remove(filename)

            except Exception as e:
                st.error(f"Error generating PDF: {str(e)}")
        else:
            st.warning("No chat history to export!")

# Main chat interface
# Add header image

st.title("🎓 IQRA UNIVERSITY Chatbot")

# st.image("https://img.freepik.com/premium-vector/mental-health-awareness-month-take-care-your-body-take-care-your-health-increase-awareness_758894-821.jpg?w=1380", use_column_width=True)

# st.image("D:\Final Project\PythonDemoProject3\images\may-is-mental-health-awareness-month-diversity-silhouettes-of-adults-and-children-of-different-nationalities-and-appearances-colorful-people-contour-in-flat-style-vector.jpg")

st.image(
    "https://static.vecteezy.com/system/resources/previews/001/912/491/large_2x/set-of-scenes-business-people-meeting-with-infographics-presentation-free-vector.jpg",
    use_column_width=True,
)

# st.image("D:\Final Project\PythonDemoProject3\images\may-is-mental-health-awareness-month-diversity-silhouettes-of-adults-and-children-of-different-nationalities-and-appearances-colorful-people-contour-in-flat-style-vector-2.jpg")

# st.image("https://static.vecteezy.com/system/resources/previews/039/630/872/large_2x/may-is-mental-health-awareness-month-diversity-silhouettes-of-adults-and-children-of-different-nationalities-and-appearances-colorful-people-contour-in-flat-style-vector.jpg", use_column_width=True)
# st.image("https://static.vecteezy.com/system/resources/previews/040/941/494/non_2x/may-is-mental-health-awareness-month-banner-with-silhouettes-of-diverse-people-and-green-ribbon-women-and-men-of-different-ages-religions-and-races-design-for-info-importance-psychological-state-vector.jpg", use_column_width=True)
# st.image("https://static.vecteezy.com/system/resources/previews/038/147/547/non_2x/may-is-mental-health-awareness-month-banner-horizontal-design-with-man-women-children-old-people-silhouette-in-flat-style-informing-about-importance-of-good-state-of-mind-well-being-presentation-vector.jpg", use_column_width=True)


if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "conversational_chain" not in st.session_state:
    st.session_state.conversational_chain = None

# Display chat messages
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
user_input = st.chat_input("Ask a question about IQRA UNIVERSITY")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Loading the knowledge base and generating your answer..."):
            try:
                if st.session_state.conversational_chain is None:
                    st.session_state.vectorstore = setup_vectorstore()
                    st.session_state.conversational_chain = chat_chain(
                        st.session_state.vectorstore
                    )

                retrieved_documents = st.session_state.vectorstore.invoke(user_input)
                if not retrieved_documents:
                    assistant_response = (
                        "I couldn't find information about that in the university "
                        "documents currently loaded. Please contact the relevant "
                        "IQRA University office for confirmation."
                    )
                else:
                    response = st.session_state.conversational_chain.invoke(
                        {"question": user_input}
                    )
                    assistant_response = response["answer"]
            except Exception as exc:
                assistant_response = (
                    f"The answer request failed ({type(exc).__name__}). "
                    "Check the app logs and Groq API key in Streamlit Secrets."
                )

        st.markdown(assistant_response)
        st.session_state.chat_history.append(
            {"role": "assistant", "content": assistant_response}
        )
