# LangGraph Lecture 9: Observability & RAG Integration

## 1. Overview: Production-Ready Intelligence

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    OBSERVABILITY + RAG: TWO PILLARS                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  OBSERVABILITY (LangSmith)              RAG (Retrieval-Augmented Generation)│
│  ─────────────────────────────          ────────────────────────────────    │
│                                                                             │
│  • Trace every execution                  • Ground LLM in private docs      │
│  • Token usage & costs                    • Eliminate knowledge cutoff      │
│  • Latency monitoring                     • Reduce hallucination            │
│  • Debug failures                         • Privacy for sensitive data      │
│  • Thread-based conversations             • Context-aware answers           │
│  • Projects organize traces               • Mix with tools & MCP            │
│                                                                             │
│  TOGETHER: Observable, knowledgeable, production-grade agents!              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## PART A: OBSERVABILITY WITH LANGSMITH

---

## 2. Why Observability Matters

### 2.1 The Blind Spot Problem

```
WITHOUT OBSERVABILITY:
─────────────────────────────────────────────────────────────────────────────
User: "Why did the agent give wrong answer?"
Developer: "I don't know... it worked in testing."
           "How many tokens did that cost?" → "No idea."
           "Why was it slow?" → "Maybe the LLM?"
           "What tools were called?" → "Can't see."
           "Show me the conversation flow." → "Only final output."

PROBLEM: Black box → Hard to debug, optimize, or trust.
```

### 2.2 Observability Definition

> **Observability** = The ability to understand the internal state of a system by examining its external outputs. In LLM apps: tracing every execution, token usage, latency, tool calls, and conversation flow.

```
OBSERVABILITY PILLARS:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────┬─────────────────┬─────────────────┬─────────────────┐
│    TRACES       │    METRICS      │    LOGS         │   THREADS       │
│  ──────────     │  ─────────      │  ─────          │   ───────       │
│ • Full exec     │ • Token count   │ • Errors        │ • Conversation  │
│   flow          │ • Latency       │ • Warnings      │   history       │
│ • Node timings  │ • Cost per run  │ • Debug info    │ • Multi-turn    │
│ • Tool calls    │ • Success rate  │ • Custom events │ • Context mgmt  │
│ • LLM params    │ • Throughput    │                 │ • Session mgmt  │
└─────────────────┴─────────────────┴─────────────────┴─────────────────┘
```

---

## 3. LangSmith: The Observability Platform

### 3.1 What is LangSmith?

> **LangSmith** is a platform for debugging, testing, evaluating, and monitoring LLM applications. It integrates natively with LangGraph (and LangChain) via environment variables — **zero code changes required**.

### 3.2 Setup: Zero-Code Integration

```bash
# 1. Create LangSmith account: https://smith.langchain.com
# 2. Generate API Key: Settings → API Keys → Create
# 3. Set environment variables:

# .env file
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=lsv2_pt_xxxxxxxxxxxxxxxxxxxxxxxx
LANGCHAIN_PROJECT=My-Chatbot-Project

# 4. That's it! LangGraph auto-traces everything.
```

```python
# Alternative: Set in code (before importing langgraph)
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_API_KEY"] = "your-api-key"
os.environ["LANGCHAIN_PROJECT"] = "Chatbot-Project"
```

### 3.3 What Gets Traced Automatically

| Component | Traced Data |
|-----------|-------------|
| **Graph Nodes** | Input, output, duration, status |
| **LLM Calls** | Model, prompt, response, tokens, latency |
| **Tool Calls** | Tool name, args, result, duration |
| **Conditional Edges** | Routing decision, path taken |
| **Checkpoints** | State at each superstep |
| **Interruptions** | HITL pauses, resume events |
| **Streaming** | Token chunks, first-token latency |

---

## 4. LangSmith Dashboard Deep Dive

### 4.1 Project Organization

```
LANGSMITH HIERARCHY:
─────────────────────────────────────────────────────────────────────────────
PROJECT (e.g., "Chatbot-Project")
├── TRACE 1 (Turn 1: User "Hi" → Bot "Hello!")
│   ├── chat_node → ChatOpenAI (input, output, tokens, latency)
│   └── Status: Success
├── TRACE 2 (Turn 2: User "My name is Nitesh" → Bot "Nice to meet you!")
│   ├── chat_node → ChatOpenAI
│   └── Status: Success
├── TRACE 3 (Turn 3: User "What's my name?" → Bot "Your name is Nitesh")
│   ├── chat_node → ChatOpenAI
│   └── Status: Success
│
├── THREAD: "user-123-session-1"
│   ├── Contains: Trace 1, Trace 2, Trace 3
│   └── Shows: Full conversation flow
│
└── THREAD: "user-456-session-2"
    ├── Contains: Separate conversation
    └── Isolated from Thread 1
```

### 4.2 Trace Detail View

```
TRACE INSPECTION (Click any trace):
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│ Trace: "chat_node → ChatOpenAI"                                         │
├─────────────────────────────────────────────────────────────────────────┤
│ INPUT:                                                                  │
│ {                                                                       │
│   "messages": [                                                         │
│     HumanMessage("What's my name?"),                                    │
│     AIMessage("Your name is Nitesh!")                                   │
│   ]                                                                     │
│ }                                                                       │
├─────────────────────────────────────────────────────────────────────────┤
│ OUTPUT:                                                                 │
│ {                                                                       │
│   "messages": [                                                         │
│     AIMessage("Based on our conversation, your name is Nitesh!")        │
│   ]                                                                     │
│ }                                                                       │
├─────────────────────────────────────────────────────────────────────────┤
│ METADATA:                                                               │
│ • Model: gpt-4o-mini                                                    │
│ • Temperature: 0.7                                                      │
│ • Input tokens: 45                                                      │
│ • Output tokens: 23                                                     │
│ • Total tokens: 68                                                      │
│ • Latency: 1.23s                                                        │
│ • First token latency: 0.45s                                            │
│ • Status: Success                                                       │
│ • Start time: 2025-01-15 10:30:45 UTC                                   │
│ • End time: 2025-01-15 10:30:46 UTC                                     │
├─────────────────────────────────────────────────────────────────────────┤
│ CHILD SPANS (if tools used):                                            │
│ ├── tool_node → calculator (args: "15*20", result: "300")               │
│ └── tool_node → search (query: "AI news", results: [...])               │
└─────────────────────────────────────────────────────────────────────────┘
```

### 4.3 Threads: Conversation Management

```python
# THREAD_ID IS THE KEY
config = {"configurable": {"thread_id": "user-123-session-1"}}

# Each thread = isolated conversation history
# LangSmith groups traces by thread_id automatically

# Benefits:
# 1. Full conversation history in one view
# 2. Debug multi-turn issues
# 3. Compare threads (A/B testing)
# 4. Privacy: separate users = separate threads
```

---

## 5. Advanced Observability Patterns

### 5.1 Custom Metadata & Tags

```python
# ADD CUSTOM METADATA TO TRACES
from langsmith import traceable

@traceable(name="custom_chat_node", metadata={"version": "2.1", "feature": "rag"})
async def chat_node(state):
    # This node's trace will have custom metadata
    response = await llm.ainvoke(state["messages"])
    return {"messages": [response]}

# Or at invocation time:
config = {
    "configurable": {"thread_id": "user-123"},
    "tags": ["production", "v2.1", "rag-enabled"],
    "metadata": {
        "user_tier": "premium",
        "feature_flags": {"rag": True, "mcp": True},
        "deployment": "aws-us-east-1"
    }
}
result = await app.ainvoke(input, config=config)
```

### 5.2 Cost & Token Tracking

```python
# LANGSMITH AUTOMATICALLY TRACKS:
# • Input tokens (prompt + context)
# • Output tokens (completion)
# • Total tokens per trace
# • Estimated cost (based on model pricing)

# VIEW IN DASHBOARD:
# Project → Analytics → Token Usage
# - Cost per trace
# - Cost per thread
# - Daily/monthly trends
# - Model comparison
```

### 5.3 Latency Analysis

```
LATENCY BREAKDOWN PER TRACE:
─────────────────────────────────────────────────────────────────────────────
Total: 2.34s
├── chat_node: 1.89s
│   └── ChatOpenAI: 1.78s
│       ├── First token: 0.52s
│       └── Streaming: 1.26s
├── tool_node: 0.31s
│   ├── calculator: 0.02s
│   └── web_search: 0.29s
├── checkpointer: 0.05s
└── Overhead: 0.10s

OPTIMIZATION TARGETS:
• Reduce LLM latency (smaller model, caching)
• Parallelize tool calls
• Optimize checkpointer (async)
```

### 5.4 Debugging Failures

```python
# FAILURE TRACES SHOW:
# ─────────────────────────────────────────────────────────────────────────────
# Status: ERROR
# Error: RateLimitError: Rate limit exceeded
# Stack trace: Full Python traceback
# Input that caused failure
# Partial state at failure point

# DEBUGGING WORKFLOW:
# 1. Filter traces by Status: Error
# 2. Click failed trace
# 3. Inspect input → reproduce locally
# 3. Fix → redeploy → verify in traces
```

---

## 6. LangSmith Evaluation (Beyond Observability)

### 6.1 Dataset Creation

```python
# CREATE EVALUATION DATASET
from langsmith import Client

client = Client()

# Create dataset
dataset = client.create_dataset(
    dataset_name="chatbot-qa-eval",
    description="QA pairs for chatbot evaluation"
)

# Add examples
examples = [
    {"inputs": {"question": "What is RAG?"}, 
     "outputs": {"answer": "Retrieval-Augmented Generation..."}},
    {"inputs": {"question": "How does LangGraph work?"}, 
     "outputs": {"answer": "LangGraph is an orchestration framework..."}},
]

client.create_examples(dataset_id=dataset.id, examples=examples)
```

### 6.2 Running Evaluations

```python
# DEFINE EVALUATORS
from langsmith.evaluation import evaluate
from langsmith.schemas import Run, Example

def accuracy_evaluator(run: Run, example: Example) -> dict:
    # Compare predicted vs expected
    predicted = run.outputs.get("answer", "")
    expected = example.outputs.get("answer", "")
    
    # Simple contains check (or use LLM-as-judge)
    score = 1.0 if expected.lower() in predicted.lower() else 0.0
    return {"key": "accuracy", "score": score}

def latency_evaluator(run: Run, example: Example) -> dict:
    latency = run.latency_ms or 0
    return {"key": "latency_ms", "score": latency}

# RUN EVALUATION
results = evaluate(
    lambda inputs: app.invoke(inputs),  # Your app
    data="chatbot-qa-eval",              # Dataset name
    evaluators=[accuracy_evaluator, latency_evaluator],
    experiment_prefix="chatbot-v2.1",
    max_concurrency=5,
)

print(results)
# {'accuracy': 0.92, 'latency_ms': 1234}
```

---

## PART B: RAG INTEGRATION IN LANGGRAPH

---

## 7. RAG Fundamentals Recap

### 7.1 Why RAG? Three Core Problems

| Problem | Description | RAG Solution |
|---------|-------------|--------------|
| **Outdated Knowledge** | LLMs have knowledge cutoff (e.g., Aug 2024) | Retrieve current docs at query time |
| **Privacy** | LLMs don't know your private docs | Connect private docs securely |
| **Hallucination** | LLMs confidently generate false info | Ground responses in retrieved context |

### 7.2 RAG Architecture

```
RAG PIPELINE:
─────────────────────────────────────────────────────────────────────────────
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   LOAD      │───▶│   SPLIT     │───▶│   EMBED     │───▶│   STORE     │
│  (PDF/Doc)  │    │  (Chunks)   │    │  (Vectors)  │    │  (VectorDB) │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
                                                                  │
                                                                  ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  ANSWER     │◀───│   PROMPT    │◀───│  RETRIEVE   │◀───│   QUERY     │
│  (LLM)      │    │  (Context)  │    │  (Top-k)    │    │  (Embed)    │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

---

## 8. Building RAG from Scratch in LangGraph

### 8.1 Dependencies

```bash
pip install langchain-openai langchain-community faiss-cpu pypdf
# Or: pip install langchain langgraph langchain-openai faiss-cpu pypdf
```

### 8.2 Document Ingestion Pipeline

```python
# ============================================
# RAG INGESTION: PDF → Chunks → Embeddings → FAISS
# ============================================

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import os

def ingest_pdf(pdf_path: str, persist_path: str = "faiss_index") -> FAISS:
    """
    Complete ingestion pipeline: Load → Split → Embed → Store
    """
    # 1. LOAD
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages")
    
    # 2. SPLIT
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")
    
    # 3. EMBED
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # 4. STORE (FAISS)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # 5. PERSIST
    vectorstore.save_local(persist_path)
    print(f"Saved vectorstore to {persist_path}")
    
    return vectorstore

# Usage
vectorstore = ingest_pdf("my_document.pdf")
```

### 8.3 Retriever Tool

```python
# ============================================
# RETRIEVER AS LANGCHAIN TOOL
# ============================================

from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Load persisted vectorstore
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

# Create retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}  # Top 4 chunks
)

@tool
def rag_search(query: str) -> str:
    """
    Search uploaded documents for relevant information.
    Use this when user asks about content from uploaded PDFs.
    """
    docs = retriever.invoke(query)
    
    if not docs:
        return "No relevant information found in uploaded documents."
    
    # Format results with metadata
    results = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "unknown")
        results.append(f"[Chunk {i+1} | Source: {source} | Page: {page}]\n{doc.page_content}")
    
    return "\n\n---\n\n".join(results)

# Test
result = rag_search.invoke({"query": "What is Google Brain?"})
print(result)
```

---

## 9. Integrating RAG into LangGraph Chatbot

### 9.1 Complete RAG-Enabled Chatbot

```python
# ============================================
# COMPLETE RAG CHATBOT WITH TOOLS + MCP
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from typing import TypedDict, Annotated
from langgraph.graph import add_messages
import yfinance as yf
import json

# ─────────────────────────────────────────────
# 1. TOOLS
# ─────────────────────────────────────────────

# Calculator
@tool
def calculator(expression: str) -> str:
    """Evaluate mathematical expressions."""
    try:
        import math
        allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        allowed.update({"abs": abs, "round": round})
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"

# Web Search
search_tool = DuckDuckGoSearchRun()

# Stock Price
@tool
def get_stock_price(symbol: str) -> str:
    """Get current stock price."""
    try:
        ticker = yf.Ticker(symbol.upper())
        info = ticker.info
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        prev = info.get("previousClose")
        change = price - prev if price and prev else 0
        pct = (change / prev * 100) if prev else 0
        return json.dumps({
            "symbol": symbol.upper(), "price": price, "change": change,
            "change_pct": round(pct, 2), "currency": info.get("currency", "USD")
        })
    except Exception as e:
        return json.dumps({"error": str(e)})

# ─────────────────────────────────────────────
# 2. RAG SETUP
# ─────────────────────────────────────────────

RAG_PERSIST_PATH = "faiss_index"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

def get_or_create_vectorstore():
    """Load existing or create new vectorstore."""
    if os.path.exists(RAG_PERSIST_PATH):
        return FAISS.load_local(
            RAG_PERSIST_PATH, embeddings, allow_dangerous_deserialization=True
        )
    return None

def ingest_pdf(pdf_path: str):
    """Ingest PDF into vectorstore."""
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(RAG_PERSIST_PATH)
    return vectorstore

# Initialize vectorstore
vectorstore = get_or_create_vectorstore()

@tool
def rag_search(query: str) -> str:
    """Search uploaded documents for relevant information."""
    global vectorstore
    
    if vectorstore is None:
        return "No documents uploaded yet. Please upload a PDF first."
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(query)
    
    if not docs:
        return "No relevant information found in uploaded documents."
    
    results = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "unknown")
        results.append(f"[Chunk {i+1} | Source: {source} | Page: {page}]\n{doc.page_content}")
    
    return "\n\n---\n\n".join(results)

# PDF ingestion function (called from frontend)
def ingest_uploaded_pdf(pdf_file_path: str):
    global vectorstore
    vectorstore = ingest_pdf(pdf_file_path)
    return f"Successfully ingested {pdf_file_path}"

# ─────────────────────────────────────────────
# 3. ALL TOOLS
# ─────────────────────────────────────────────

tools = [calculator, search_tool, get_stock_price, rag_search]

# ─────────────────────────────────────────────
# 4. LLM WITH TOOLS
# ─────────────────────────────────────────────

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# ─────────────────────────────────────────────
# 5. STATE & GRAPH
# ─────────────────────────────────────────────

class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: ChatState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

tool_node = ToolNode(tools)

def should_continue(state: ChatState):
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END

graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", tool_node)
graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "chatbot")

# ─────────────────────────────────────────────
# 6. COMPILE WITH PERSISTENCE
# ─────────────────────────────────────────────

checkpointer = SqliteSaver.from_conn_string("sqlite:///rag_chatbot.db")
app = graph.compile(checkpointer=checkpointer)

# ─────────────────────────────────────────────
# 7. USAGE
# ─────────────────────────────────────────────

config = {"configurable": {"thread_id": "rag-chat-1"}}

# Ingest PDF first
ingest_uploaded_pdf("my_document.pdf")

# Chat
queries = [
    "Hello!",
    "Based on the uploaded document, what is Google Brain?",
    "What are the main achievements of Google Brain?",
    "What's AAPL stock price?",
    "Calculate 15% of 2450"
]

for query in queries:
    print(f"\nUser: {query}")
    result = app.invoke({"messages": [HumanMessage(query)]}, config=config)
    print(f"Bot: {result['messages'][-1].content[:200]}...")
```

---

## 10. Frontend Integration (Streamlit)

### 10.1 PDF Upload Handler

```python
# ============================================
# STREAMLIT FRONTEND WITH PDF UPLOAD
# ============================================

import streamlit as st
import tempfile
import os

# PDF Upload in Sidebar
with st.sidebar:
    st.header("📄 Document Upload")
    uploaded_file = st.file_uploader(
        "Upload PDF for RAG", 
        type=["pdf"],
        help="Upload a PDF to chat with its content"
    )
    
    if uploaded_file:
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        
        # Ingest
        with st.spinner("Processing PDF..."):
            result = ingest_uploaded_pdf(tmp_path)
            st.success(result)
        
        # Cleanup
        os.unlink(tmp_path)

# Chat interface (same as before but with RAG tool available)
# ... existing chat code ...
```

### 10.2 Thread Handling for RAG

```python
# THREAD MANAGEMENT FOR RAG CHATBOT
# ─────────────────────────────────────────────────────────────────────────────

# Each conversation = new thread_id
# RAG documents persist in FAISS (global) but thread isolates conversation

def get_thread_id():
    """Generate or retrieve thread_id from session."""
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"
    return st.session_state.thread_id

def new_conversation():
    """Start fresh conversation (new thread)."""
    st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []

config = {"configurable": {"thread_id": get_thread_id()}}
```

---

## 11. Observing RAG with LangSmith

### 11.1 RAG Trace Visualization

```
RAG TRACE IN LANGSMITH:
─────────────────────────────────────────────────────────────────────────────
Trace: "User: What is Google Brain?"
├── chat_node
│   ├── Input: messages + tool definitions (including rag_search)
│   ├── LLM decides: Call rag_search("Google Brain")
│   └── Output: AIMessage with tool_calls=[rag_search]
├── tool_node (rag_search)
│   ├── Input: {"query": "Google Brain"}
│   ├── FAISS retrieval: 4 chunks retrieved
│   ├── Chunks: [Google Brain history, TensorFlow, Transformers, etc.]
│   └── Output: ToolMessage with retrieved context
├── chat_node (second pass)
│   ├── Input: Original question + retrieved chunks
│   ├── LLM generates: Grounded answer with citations
│   └── Output: Final answer
└── METRICS:
    • Total latency: ~8-9s (retrieve + LLM)
    • Tokens: ~2000 (context + answer)
    • Tool calls: 1 (rag_search)
```

### 11.2 Monitoring RAG Performance

```python
# CUSTOM RAG METRICS
@traceable(name="rag_retrieval", metadata={"component": "retriever"})
def rag_search(query: str) -> str:
    start = time.time()
    docs = retriever.invoke(query)
    retrieval_time = time.time() - start
    
    # Log custom metrics
    from langsmith import get_current_run_tree
    run = get_current_run_tree()
    if run:
        run.metadata.update({
            "retrieval_time_ms": retrieval_time * 1000,
            "num_chunks": len(docs),
            "chunk_sizes": [len(d.page_content) for d in docs]
        })
    
    # Format results...
    return formatted_results
```

---

## 12. Advanced RAG Patterns

### 12.1 Hybrid Search (Keyword + Semantic)

```python
from langchain_community.vectorstores import FAISS
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

# Semantic retriever (FAISS)
faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Keyword retriever (BM25)
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 4

# Hybrid: Combine both
hybrid_retriever = EnsembleRetriever(
    retrievers=[faiss_retriever, bm25_retriever],
    weights=[0.7, 0.3]  # 70% semantic, 30% keyword
)

@tool
def hybrid_rag_search(query: str) -> str:
    docs = hybrid_retriever.invoke(query)
    # Format...
```

### 12.2 Multi-Document RAG with Namespaces

```python
# SEPARATE VECTORSTORES PER DOCUMENT
class MultiDocRAG:
    def __init__(self):
        self.stores = {}  # doc_id → FAISS
    
    def add_document(self, doc_id: str, pdf_path: str):
        vectorstore = ingest_pdf(pdf_path)
        self.stores[doc_id] = vectorstore
    
    def search(self, query: str, doc_ids: list = None) -> str:
        if doc_ids is None:
            doc_ids = list(self.stores.keys())
        
        all_docs = []
        for doc_id in doc_ids:
            if doc_id in self.stores:
                retriever = self.stores[doc_id].as_retriever(search_kwargs={"k": 2})
                docs = retriever.invoke(query)
                for d in docs:
                    d.metadata["doc_id"] = doc_id
                all_docs.extend(docs)
        
        return format_results(all_docs)
```

### 12.3 RAG with Citations

```python
@tool
def rag_search_with_citations(query: str) -> str:
    """Search with automatic citation generation."""
    docs = retriever.invoke(query)
    
    if not docs:
        return "No relevant information found."
    
    results = []
    for i, doc in enumerate(docs):
        citation = f"[{i+1}]"
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "unknown")
        results.append(f"{citation} {doc.page_content}\n(Source: {source}, Page {page})")
    
    # Return both context and citation map
    context = "\n\n".join(results)
    return f"CONTEXT:\n{context}\n\nCITATIONS: Use [1], [2], etc. to cite sources."
```

---

## 13. Complete Architecture: RAG + Tools + MCP + Observability

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MULTI-UTILITY CHATBOT ARCHITECTURE                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  USER INTERFACE (Streamlit)                                                 │
│  ├── Chat Interface                                                         │
│  ├── PDF Upload → ingest_pdf() → FAISS                                      │
│  ├── Thread Management (new conversation = new thread_id)                   │
│  └── Sidebar: Document status, Thread history                               │
│        │                                                                    │
│        ▼                                                                    │
│  LANGGRAPH GRAPH (with checkpointer)                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  CHAT NODE (LLM + Tools)                                            │    │
│  │  • bind_tools([calc, search, stock, rag_search])                    │    │
│  │  • System prompt: "Use rag_search for document questions"           │    │
│  └──────────────────────────┬──────────────────────────────────────────┘    │
│                             │                                               │
│                    ┌────────┴────────┐                                      │
│                    ▼                 ▼                                      │
│             ┌─────────────┐    ┌─────────────┐                              │
│             │  TOOL NODE  │    │  (loop)     │                              │
│             │  (ToolNode) │    │             │                              │
│             └──────┬──────┘    └─────────────┘                              │
│                    │                                                        │
│          ┌─────────┼─────────┬─────────┬─────────┐                          │
│          ▼         ▼         ▼         ▼         ▼                          │
│    ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐                   │ 
│    │ Calc   │ │ Search │ │ Stock  │ │ RAG    │ │ MCP    │                   │
│    │ Tool   │ │ Tool   │ │ Tool   │ │ Tool   │ │ Tools  │                   │
│    └────────┘ └────────┘ └────────┘ └────────┘ └────────┘                   │
│        │         │         │         │         │                            │
│        ▼         ▼         ▼         ▼         ▼                            │
│  ┌──────────────────────────────────────────────────────────────────┐       │
│  │                    FAISS VECTORSTORE (RAG)                       │       │
│  │  • Persisted to disk (faiss_index/)                              │       │
│  │  • ingest_pdf() → load → split → embed → store                   │       │
│  │  • Retrieved by rag_search tool                                  │       │
│  └──────────────────────────────────────────────────────────────────┘       │
│        │                                                                    │
│        ▼                                                                    │
│  OBSERVABILITY LAYER (LangSmith)                                            │
│  • Auto-traces every node, tool, LLM call                                   │
│  • Threads group conversation traces                                        │
│  • Token usage, latency, costs tracked                                      │
│  • Custom metadata: rag_retrieval_time, chunks_retrieved                    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 14. Quick Reference: Observability & RAG Cheat Sheet

```python
# ============================================
# OBSERVABILITY QUICK REFERENCE
# ============================================

# SETUP (Zero code changes)
# .env:
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your-key
LANGCHAIN_PROJECT=my-project

# CUSTOM METADATA
config = {
    "configurable": {"thread_id": "user-123"},
    "tags": ["prod", "v2.1"],
    "metadata": {"user_tier": "premium"}
}

# TRACEABLE FUNCTIONS
from langsmith import traceable

@traceable(name="my_node", metadata={"version": "1.0"})
def my_node(state): ...

# EVALUATION
from langsmith import evaluate
results = evaluate(
    lambda x: app.invoke(x),
    data="my-dataset",
    evaluators=[accuracy, latency],
    experiment_prefix="v2.1"
)

# ============================================
# RAG QUICK REFERENCE
# ============================================

# INGESTION
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

loader = PyPDFLoader("doc.pdf")
docs = loader.load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())
vectorstore.save_local("faiss_index")

# RETRIEVER TOOL
vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

@tool
def rag_search(query: str) -> str:
    docs = retriever.invoke(query)
    return "\n\n".join([f"[{i}] {d.page_content}" for i, d in enumerate(docs)])

# HYBRID RETRIEVER
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

bm25 = BM25Retriever.from_documents(chunks)
ensemble = EnsembleRetriever(retrievers=[faiss_retriever, bm25], weights=[0.7, 0.3])

# STREAMLIT UPLOAD
uploaded = st.file_uploader("Upload PDF", type="pdf")
if uploaded:
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(uploaded.getvalue())
        ingest_pdf(f.name)
```

---

## 15. Common Pitfalls & Solutions

### 15.1 Observability Pitfalls

| Pitfall | Solution |
|---------|----------|
| **No traces appearing** | Check `LANGCHAIN_TRACING_V2=true` and valid API key |
| **Traces not grouped** | Ensure `thread_id` passed in config |
| **High latency in traces** | Enable streaming; check LLM model size |
| **Missing tool traces** | Use `ToolNode` not manual tool execution |
| **Cost not showing** | LangSmith calculates automatically; check model pricing |

### 15.2 RAG Pitfalls

| Pitfall | Solution |
|---------|----------|
| **Irrelevant retrieval** | Increase chunk overlap; try hybrid search; improve chunking |
| **Context too long** | Reduce `k`; summarize chunks; use smaller chunks |
| **Hallucination persists** | Improve prompt: "Only use provided context"; add citations |
| **PDF parsing fails** | Try different loaders (PyMuPDF, pdfplumber); check PDF structure |
| **Vectorstore not persisting** | Call `save_local()`; check file permissions; use absolute paths |
| **Slow retrieval** | Use smaller embedding model; reduce `k`; use FAISS GPU |

---

## 16. Key Takeaways

### Observability (LangSmith)
| Concept | Essence |
|---------|---------|
| **Zero-Code Setup** | 4 env vars → full tracing |
| **Projects** | Organize traces by application |
| **Traces** | Single execution (one turn) |
| **Threads** | Conversation history (multi-turn) |
| **Metrics** | Tokens, latency, cost, errors |
| **Evaluation** | Dataset-driven quality testing |
| **Debugging** | Full input/output/state at each node |

### RAG in LangGraph
| Concept | Essence |
|---------|---------|
| **Pipeline** | Load → Split → Embed → Store → Retrieve → Generate |
| **Vector Store** | FAISS (local), Chroma, PGVector, Pinecone |
| **Retriever Tool** | Standard LangChain tool wrapped around retriever |
| **Integration** | Just another tool in `bind_tools()` |
| **Chunking** | 1000/200 typical; adjust for domain |
| **Hybrid Search** | Semantic + keyword (BM25) for best recall |
| **Citations** | Include source metadata in tool output |

### Combined Power
| Concept | Essence |
|---------|---------|
| **Multi-Utility** | Chat + Tools + MCP + RAG in one graph |
| **Thread Isolation** | Each conversation = separate thread_id |
| **Observability** | See RAG retrieval, tool calls, LLM reasoning |
| **Production Ready** | Persistence + Streaming + HITL + Eval |

---

## 17. Resources & References

### Videos
- **LangSmith Crash Course:** https://youtu.be/4FFspU4riHk
- **RAG for Beginners:** https://youtu.be/X0btK9X0Xnk

### Official Documentation
- **LangSmith:** https://docs.langchain.com/langsmith/observability
- **LangGraph RAG:** https://docs.langchain.com/oss/python/langgraph/rag
- **LangGraph Streaming:** https://docs.langchain.com/oss/python/langgraph/streaming
- **FAISS:** https://github.com/facebookresearch/faiss
