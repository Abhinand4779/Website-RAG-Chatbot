import os

os.environ["USER_AGENT"] = "website-rag-bot"

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

#LOAD WEBSITE

url = "https://novoxedtechllp.com"  

loader = WebBaseLoader(url)
documents = loader.load()

print(f"✅ Successfully Loaded {len(documents)} web documents")

#SPLIT TEXT
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

docs = splitter.split_documents(documents)

print(f"✅ Successfully Created {len(docs)} chunks")

#EMBEDDINGS (LOCAL)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


#VECTOR DATABASE ENTRY
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

#LOCAL LLM (OLLAMA)

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)



#PROMPT


prompt = ChatPromptTemplate.from_template("""
Answer the question using ONLY the website context.

Context:
{context}

Question:
{input}

Answer:
""")


#CREATE RAG CHAIN

document_chain = create_stuff_documents_chain(llm, prompt)
qa_chain = create_retrieval_chain(retriever, document_chain)

print("\n✅ Website RAG Chatbot Ready!")
print("Type 'exit' to quit.\n")


#CHAT LOOP

while True:
    query = input("Ask a question: ")

    if query.lower() == "exit":
        break

    response = qa_chain.invoke({"input": query})

    print("\n🤖 Answer:")
    print(response["answer"])
    print("\n" + "-"*50)