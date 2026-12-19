
import os
import re
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled
)

load_dotenv()

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="YouTube RAG Assistant",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 YouTube Video RAG Assistant")
st.write("Ask questions about any YouTube video using its transcript.")

# -------------------------------
# VIDEO ID EXTRACTION
# -------------------------------

def extract_youtube_video_id(url: str) -> str | None:

    pattern = (
        r'(?:https?://)?'
        r'(?:www\.)?'
        r'(?:youtube\.com/(?:watch\?v=|embed/|shorts/)|youtu\.be/)'
        r'([a-zA-Z0-9_-]{11})'
    )

    match = re.search(pattern, url)

    return match.group(1) if match else None


# -------------------------------
# EMBEDDING MODEL
# -------------------------------

@st.cache_resource
def load_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -------------------------------
# LLM INITIALIZATION
# -------------------------------

def load_llm():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.3,
        max_tokens=200,
        api_key=api_key
    )


# -------------------------------
# TRANSCRIPT EXTRACTION
# -------------------------------

# def get_video_transcript(video_id):

#     ytt_api = YouTubeTranscriptApi()

#     transcript = ytt_api.fetch(
#         video_id,
#         languages=["en"]
#     )

#     transcript_text = " ".join(
#         snippet.text for snippet in transcript
#     )

#     return transcript_text



def get_video_transcript(video_id):

    ytt_api = YouTubeTranscriptApi()

    # First try English, then Hindi
    languages = ["en", "hi"]

    transcript = ytt_api.fetch(
        video_id,
        languages=languages
    )

    transcript_text = " ".join(
        snippet.text for snippet in transcript
    )

    return transcript_text



# -------------------------------
# TEXT SPLITTING
# -------------------------------

def split_transcript(transcript_text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(transcript_text)

    return chunks


# -------------------------------
# VECTOR DATABASE
# -------------------------------

def create_vectorstore(chunks, embedding_model):

    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embedding_model
    )

    return vectorstore


# -------------------------------
# RAG QUESTION ANSWERING
# -------------------------------

def get_answer(question, retriever, model):

    retrieved_docs = retriever.invoke(question)

    context_text = " ".join(
        [doc.page_content for doc in retrieved_docs]
    )

    prompt = PromptTemplate(
        template="""
        You are a helpful assistant.
        Answer the question using only the following context.

        If the answer is not available in the context,
        say that the information is not available in the video.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """,
        input_variables=["context", "question"]
    )

    final_prompt = prompt.invoke({
        "context": context_text,
        "question": question
    })

    answer = model.invoke(final_prompt)

    return answer.content


# -------------------------------
# STREAMLIT SESSION STATE
# -------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "video_id" not in st.session_state:
    st.session_state.video_id = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# -------------------------------
# SIDEBAR
# -------------------------------

with st.sidebar:

    st.header("Video Configuration")

    youtube_url = st.text_input(
        "Enter YouTube URL",
        placeholder="https://www.youtube.com/watch?v=..."
    )

    process_button = st.button(
        "Process Video",
        type="primary",
        use_container_width=True
    )

    st.divider()

    st.caption("Powered by LangChain, ChromaDB, HuggingFace and Groq.")


# -------------------------------
# PROCESS VIDEO
# -------------------------------

if process_button:

    video_id = extract_youtube_video_id(youtube_url)

    if not video_id:

        st.error("Please enter a valid YouTube URL.")

    else:

        try:

            with st.spinner("Fetching YouTube transcript..."):

                transcript_text = get_video_transcript(video_id)

            if not transcript_text.strip():

                st.error("Transcript is empty.")

            else:

                with st.spinner("Splitting transcript into chunks..."):

                    chunks = split_transcript(transcript_text)

                with st.spinner("Creating embeddings and vector database..."):

                    embedding_model = load_embedding_model()

                    vectorstore = create_vectorstore(
                        chunks,
                        embedding_model
                    )

                st.session_state.vectorstore = vectorstore
                st.session_state.video_id = video_id
                st.session_state.chat_history = []

                st.success("Video processed successfully!")

                st.info(f"Video ID: {video_id}")
                st.info(f"Total chunks created: {len(chunks)}")

        except TranscriptsDisabled:

            st.error("Transcripts are disabled for this video.")

        except Exception as e:

            st.error(f"Error processing video: {str(e)}")


# -------------------------------
# QUESTION ANSWERING INTERFACE
# -------------------------------

st.divider()

st.subheader("💬 Ask Questions About Your Video")

if st.session_state.vectorstore is None:

    st.info("Please enter a YouTube URL and process the video first.")

else:

    question = st.chat_input("Ask something about the video...")

    if question:

        try:

            retriever = st.session_state.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 1}
            )

            model = load_llm()

            with st.spinner("Generating answer..."):

                answer = get_answer(
                    question,
                    retriever,
                    model
                )

            st.session_state.chat_history.append({
                "question": question,
                "answer": answer
            })

        except Exception as e:

            st.error(f"Error generating answer: {str(e)}")


    # DISPLAY CHAT HISTORY

    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])
