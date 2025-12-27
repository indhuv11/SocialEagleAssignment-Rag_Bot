import os
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ---------------- CONFIG ----------------
DATA_DIR = "data"
DB_DIR = "cbse_vector_db"
# --------------------------------------


def build_vector_db():
    print("📚 Loading NCERT Class 6 English PDFs...")

    documents = []
    for file in os.listdir(DATA_DIR):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DATA_DIR, file))
            documents.extend(loader.load())

    print(f"✅ Loaded {len(documents)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)

    print(f"✂️ Created {len(chunks)} text chunks")

    embeddings = OpenAIEmbeddings()

    db = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )

    db.persist()
    print("✅ Vector database built successfully")


def start_chat():
    db = Chroma(
        persist_directory=DB_DIR,
        embedding_function=OpenAIEmbeddings()
    )

    retriever = db.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(
        """
        You are a Cambridge class 4 English teacher.

        Answer ONLY using the cambridge class 4 English textbooks.
        If the answer is not found in the book, say:
        "I am unable to find this answer in the  English book."

        Context:
        {context}

        Question:
        {question}
        """
    )

    chain = (
        {"context": retriever, "question": lambda x: x}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n📘 Cambridge Class 4 English RAG Bot Ready")
    print("Type 'exit' to quit\n")

    while True:
        question = input("Student: ")
        if question.lower() == "exit":
            break

        answer = chain.invoke(question)
        print("\nBot:", answer, "\n")


# ---------------- MAIN ----------------
if __name__ == "__main__":
    if not os.path.exists(DB_DIR):
        build_vector_db()
    else:
        print("📦 Vector DB already exists. Skipping rebuild.")

    start_chat()
