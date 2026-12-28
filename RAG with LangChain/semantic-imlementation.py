# PREPROCESSING PHASE
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load documents
loader = CSVLoader(file_path="data.csv")
docs = loader.load()

# Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
all_splits = text_splitter.split_documents(docs)

# Create embeddings and index
embeddings = OpenAIEmbeddings()
vector_store = FAISS.from_documents(all_splits, embeddings)
vector_store.save_local("faiss_index.db")

# RETRIEVAL PHASE
from langchain_core.prompts import PromptTemplate
from langchain.chat_models import init_chat_model

# Load vector store
vector_store = FAISS.load_local(
    "faiss_index.db",
    embeddings=OpenAIEmbeddings(),
    allow_dangerous_deserialization=True
)


# Define retrieval function
def retrieve_knowledge(input: dict) -> dict:
    return {
        "context": vector_store.similarity_search(input["question"]),
        "question": input["question"]
    }


# Create prompt template
prompt = PromptTemplate(
    template="""Answer based only on the following context:
{context}

Question: {question}""",
    input_variables=["question", "context"]
)

# Initialize model and create chains
model = init_chat_model(model="gpt-6-luna")
generate_response = prompt | model

# Complete semantic RAG pipeline
semantic_rag = retrieve_knowledge | generate_response

# Execute
result = semantic_rag.invoke({"question": "What is consciousness?"})
print(result.text)
