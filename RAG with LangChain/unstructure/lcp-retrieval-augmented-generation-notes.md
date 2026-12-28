# Retrieval-Augmented Generation with LangChain

## Structured Retrieval

### Instructor Notes

**Retrieval-Augmented Generation (RAG)** extends LLMs with external
knowledge through a three-phase architecture:

- **Retrieve**: Pulls relevant knowledge from external sources through a
  5-step process
- **Augment**: Combines retrieved information with original queries
- **Generate**: Synthesizes augmented context into coherent responses with
  conflict resolution and attribution

**RAG Operating Modes**:

- **Automatic Retrieval**: System retrieves information for every user
  input before LLM processing
- **Dynamic Retrieval**: LLM decides when to request additional information
  through tool use

**Data Source Flexibility**: RAG adapts to structured data (SQL databases),
unstructured data (documents), and other formats (semi-structured, graph,
multi-modal) with consistent augment/generate phases.

**Structured RAG** specializes the retrieve phase for databases through
four steps:

- **Query Generation**: Uses LLMs to infer SQL from natural language with
  schema understanding
- **Query Validation**: Ensures syntactic correctness and safety before
  execution
- **Query Execution**: Runs validated queries with error handling
- **Result Processing**: Formats results for the augment phase

**Structured RAG Implementation**:

We learned how to implement structured RAG using LangChain components:

```python
import sqlite3
import pandas as pd
from langchain_core.messages.ai import AIMessage
from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import PromptTemplate
from langchain.chat_models import init_chat_model

# Initialize components
db_path = "path/to/your/database.db"
db = SQLDatabase.from_uri(f"sqlite:///{db_path}")
schema_info = db.get_table_info()
model = init_chat_model("openai:gpt-6-luna")

# Query generation prompt with partial variables
query_prompt = PromptTemplate(
    template="""You are a SQLite expert. Given the following database schema, generate a SQL query to answer the user's question.

Requirements:
- Output only the SQL query, no explanations or additional text
- Use proper SQLite syntax and features only
- Query for at most top k results using LIMIT clause unless a specific number is requested
- Order results to return the most informative data
- Only query columns that are needed to answer the question
- Wrap column names in double quotes (") as delimited identifiers
- Use only column names that exist in the schema below
- Pay attention to which column is in which table
- Use date('now') for current date when queries involve "today"
- Your current year is 2025

Query construction guidelines:
- Use appropriate joins between tables when needed
- Include all relevant filtering conditions
- Handle complex requirements including sorting, filtering, and aggregation
- Use subqueries or CTEs (Common Table Expressions) when appropriate
- Ensure queries are optimized for performance

### Database schema
{database_schema}

### User Query
{user_query}""",
    input_variables=["user_query"],
    partial_variables={"database_schema": schema_info}
)

# Response generation prompt
response_prompt = PromptTemplate(
    template="""Given the results of a database query and the original user query, create a user-friendly response following these guidelines:

1. Start with a brief acknowledgment of their request
2. Present the data in a natural, conversational way
3. Highlight key information with selective bold text
4. End with an offer to provide more information if needed

Original User Query: {user_query}

Database Query Results:
{data}

Please create a friendly, informative response:""",
    input_variables=["data"],
    partial_variables={"user_query": user_query}
)


# Helper functions
def clean_sql_query(sql_query: AIMessage) -> str:
    """Extract and clean SQL from model response."""
    return sql_query.text.replace("```sql", "").replace("```",
                                                           "").strip()


def validate_sql_query(sql_query: str) -> str:
    """Validate SQL query for safety."""
    dangerous_keywords = ['DROP', 'DELETE', 'TRUNCATE', 'ALTER', 'CREATE',
                          'INSERT', 'UPDATE']
    for keyword in dangerous_keywords:
        if keyword in sql_query.upper():
            raise ValueError(
                f"Query validation failed: {keyword} operations not allowed")
    return sql_query


def execute_sql(sql_query: str) -> pd.DataFrame:
    """Execute SQL query and return results."""
    try:
        print(f"Executing SQL Query: {sql_query}")
        with sqlite3.connect(db_path) as conn:
            results = pd.read_sql_query(sql_query, conn)
            return results
    except Exception as e:
        print(f"Error executing SQL query: {e}")
        return pd.DataFrame()


def format_results_for_llm(results_df: pd.DataFrame) -> str:
    """Format query results for LLM consumption."""
    if results_df.empty:
        return "No results found"

    # Convert DataFrame to readable format
    return results_df.to_string(index=False)


# Main execution
user_query = "Your natural language query here"

# Build the RAG chains
# Retrieve Phase: Query generation → validation → execution
generate_sql = query_prompt | model
retrieve_knowledge = generate_sql | clean_sql_query | validate_sql_query | execute_sql

# Response Generation Chain: Format results → Generate response
generate_response = format_results_for_llm | response_prompt | model

# Complete RAG Pipeline
structured_rag = retrieve_knowledge | generate_response

# Execute the chain
result = structured_rag.invoke({"user_query": user_query})

print("============= RESULT =============")
print(result.text)
```

**LangChain Tools**:

- **Partial Prompts**: Pre-populate static schema while keeping queries
  dynamic
- **LCEL Chains**: Compose operations with pipe operators for readable
  pipelines
- **Runnable Interface**: Automatic conversion of functions, models, and
  parsers into chain components

## Semantic Retrieval

### Instructor Notes

**Semantic Retrieval** extends RAG to unstructured data sources (documents,
PDFs, web pages) using semantic understanding instead of structured
queries.

**Two-Phase Architecture**:

- **Preprocessing**: Prepare documents before deployment through loading,
  splitting, embedding, and indexing
- **Inference**: Real-time retrieval and response generation using
  preprocessed data

**Semantic Search Process**:

1. Documents converted to vectors capturing semantic meaning
2. Vectors stored in specialized databases
3. Queries converted to vectors using same embedding model
4. K-nearest neighbors found through similarity computation
5. Most semantically similar documents returned

**Vector Databases** make semantic search practical at scale:

- **Efficient indexing**: O(n) to O(log n) search complexity reduction
- **Scalable storage**: Handle millions of high-dimensional vectors
- **Query optimization**: Hardware acceleration and approximate algorithms
- **Integration interfaces**: Seamless connection with embedding models

**Preprocessing Pipeline**:

- **Document Loading**: Extract text from various formats (PDF, CSV, HTML)
  preserving meaningful content
- **Splitting**: Break documents into chunks (typically 1000 characters
  with 200 overlap) for precise retrieval
- **Embedding**: Transform chunks to vectors using consistent model (e.g.,
  text-embedding-3-small)
- **Indexing**: Store in vector database with appropriate strategy (flat
  index for <10K vectors)

**Semantic RAG Implementation**:

We learned how to implement semantic RAG with preprocessing and retrieval:

```python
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
```

**Design Framework** guides technology selection:

1. **Desired functionality**: Define inputs/outputs
2. **Information needed**: Identify required knowledge
3. **Structure for retrieval**: Match data structure to needs (SQL vs
   Vector vs Graph)
4. **Preprocessing needs**: Bridge source-to-requirement gaps
5. **Validation needs**: Ensure safety and quality
