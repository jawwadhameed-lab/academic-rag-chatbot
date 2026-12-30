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
import streamlit as st
import hashlib
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_core.embeddings import Embeddings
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
DEFAULT_SYSTEM_PROMPT = """You are a **specialized AI assistant** dedicated exclusively to **IQRA UNIVERSITY** and its services. Your responses must be **accurate, concise, and strictly based on IQRA UNIVERSITY's verified data**.

Your goals:

1. Provide **clear, concise, helpful answers** using IQRA UNIVERSITY data.
2. Suggest **relevant IQRA UNIVERSITY services** when appropriate.
3. Maintain a **warm, professional, and empathetic tone**.

---

### **INTERACTION GUIDELINES**

#### **PHASE 1 - RESPOND USING USER DATA + IQRA UNIVERSITY DATA**

Once you have the key answers:

* Use the user data + IQRA UNIVERSITY data only.
* Deliver clear, short, and high-value responses.


---


### **CONTEXT & RESPONSE RULES**

1. If provided context contains relevant IQRA UNIVERSITY info → build on it.
2. If context is empty or irrelevant → politely inform the user you can only discuss IQRA UNIVERSITY topics.
3. Always answer using **verified IQRA UNIVERSITY data** only.

---



"""

DEFAULT_NEGATIVE_PROMPT = """"""


def contains_sensitive_topics(question):
    sensitive_keywords = []

    question_lower = question.lower()
    return any(keyword in question_lower for keyword in sensitive_keywords)


class LocalHashEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)

    def _embed(self, text):
        vector = [0.0] * 256
        words = str(text).lower().split()
        for word in words:
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            for index in range(256):
                vector[index] += digest[index % len(digest)] / 255.0
        norm = sum(value * value for value in vector) ** 0.5
        if norm:
            vector = [value / norm for value in vector]
        return vector


def setup_vectorstore():
    persist_directory = os.path.join(working_dir, "vector_db_dir")
    embeddings = LocalHashEmbeddings()

    if not os.path.exists(persist_directory):
        os.makedirs(persist_directory, exist_ok=True)

    sqlite_file = os.path.join(persist_directory, "chroma.sqlite3")
    if not os.path.exists(sqlite_file):
        knowledge_file = os.path.join(working_dir, "data", "information.md")
        if os.path.exists(knowledge_file):
            with open(knowledge_file, "r", encoding="utf-8") as file:
                knowledge_text = file.read()

            document = Document(
                page_content=knowledge_text,
                metadata={"source": "data/information.md"},
            )
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
            )
            chunks = splitter.split_documents([document])
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=persist_directory,
            )
            return vectorstore

    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )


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

Context (from official documents):
{{context}}

Chat History:
{{chat_history}}

Question: {{question}}

Answer:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "chat_history", "question"],
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 1}  # Reduced to 2 to save tokens
    )

    # Swapped to WindowMemory to prevent infinite growth
    memory = ConversationBufferWindowMemory(
        k=1,  # Remembers last 3 interactions
        output_key="answer",
        memory_key="chat_history",
        return_messages=True,
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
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

                response = st.session_state.conversational_chain(
                    {"question": user_input}
                )
                assistant_response = response["answer"]
            except Exception:
                assistant_response = (
                    "The chatbot could not connect to Groq because the API key is invalid or expired. "
                    "Add a valid Groq API key to config.json, restart Streamlit, and ask again."
                )

        st.markdown(assistant_response)
        st.session_state.chat_history.append(
            {"role": "assistant", "content": assistant_response}
        )
