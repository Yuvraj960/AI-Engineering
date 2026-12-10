# Topic 4: Corrective RAG (CRAG)

## 1. The Problem: Traditional RAG's "Blind Trust"

### 1.1 Traditional RAG Workflow

```
TRADITIONAL RAG PIPELINE:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│  1. USER QUERY                                                          │
│     "What is LLM?"                                                      │
│           │                                                             │
│           ▼                                                             │
│  2. EMBEDDING                                                           │
│     Query → Vector (via embedding model)                                │
│           │                                                             │
│           ▼                                                             │
│  3. RETRIEVAL (Semantic Search)                                         │
│     Vector DB → Top-k similar chunks                                    │
│     ⚠️ PROBLEM: DB returns SOMETHING even if irrelevant                 │
│           │                                                             │
│           ▼                                                             │
│  4. AUGMENTATION                                                        │
│     Query + Retrieved Docs → Prompt                                     │
│           │                                                             │
│           ▼                                                             │
│  5. GENERATION                                                          │
│     LLM generates answer using provided docs                            │
│     ⚠️ PROBLEM: LLM blindly trusts provided docs                        │
└─────────────────────────────────────────────────────────────────────────┘
```

### 1.2 The Core Problem: Blind Trust

```
THE BLIND TRUST PROBLEM:
─────────────────────────────────────────────────────────────────────────────
SCENARIO:
────────
User Query: "What is LLM?"
Vector DB Content: Only Machine Learning books (NO LLM content)

WHAT HAPPENS:
─────────────────────────────────────────────────────────────────────────────
1. Query "What is LLM?" → Embedding
2. Semantic Search in ML-only DB
3. DB returns: Random Forest, XGBoost docs (closest in vector space)
4. LLM receives: "What is LLM?" + Random Forest docs
5. LLM blindly uses Random Forest docs
6. OUTPUT: Hallucinated answer about LLMs based on Random Forest content ❌

BUSINESS IMPACT:
────────────────
Employee asks: "What's the leave policy?"
DB missing leave policy doc → Returns random HR doc
Employee follows wrong policy → Legal/HR disaster
```

---

## 2. Corrective RAG (CRAG) Architecture

### 2.1 Core Idea

> **CRAG** = RAG + **Retrieval Evaluation** + **Corrective Actions**
> 
> Instead of blindly trusting retrieval, CRAG evaluates quality first, then applies corrective strategies.

```
CRAG ARCHITECTURE:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│  USER QUERY                                                             │
│      │                                                                  │
│      ▼                                                                  │
│  ┌─────────────────┐                                                    │
│  │   RETRIEVAL     │  → Top-k documents from Vector DB                  │
│  └────────┬────────┘                                                    │
│           │                                                             │
│           ▼                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │              RETRIEVAL EVALUATOR (LLM-based)                    │    │
│  │  Input: Query + Retrieved Documents                             │    │
│  │  Output: Verdict + Confidence                                   │    │
│  │  ─────────────────────────────────────────────────────────────  │    │
│  │  VERDICT: CORRECT | INCORRECT | AMBIGUOUS                       │    │
│  └──────────────────────────┬──────────────────────────────────────┘    │
│                             │                                           │
│              ┌──────────────┼──────────────┐                            │
│              ▼              ▼              ▼                            │
│        ┌────────────┐ ┌────────────┐ ┌────────────┐                     │
│        │  CORRECT   │ │ INCORRECT  │ │ AMBIGUOUS  │                     │
│        │            │ │            │ │            │                     │
│        │ Generate   │ │ Web Search │ │ Hybrid:    │                     │
│        │ directly   │ │ + Refine   │ │ Internal + │                     │
│        │            │ │            │ │ External   │                     │
│        └────────────┘ └────────────┘ └────────────┘                     │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Three Retrieval Cases

| Case | Definition | CRAG Action |
|------|------------|-------------|
| **CORRECT** | Retrieved docs directly answer query | Use docs directly for generation |
| **INCORRECT** | Retrieved docs are irrelevant/wrong | Web Search → Refine → Generate |
| **AMBIGUOUS** | Partial relevance, mixed signals | Combine internal + external knowledge |

---

## 3. Implementation: Step-by-Step (LangGraph)

### 3.1 Setup & Dependencies

```python
# ============================================
# DEPENDENCIES
# ============================================

# pip install langgraph langchain-openai langchain-community tavily-python
# pip install sentence-transformers  # For refinement

import os
from typing import TypedDict, Annotated, List, Literal
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field
from typing import List, Optional
from tavily import TavilyClient
import uuid
```

### 3.2 Data Models (Pydantic Schemas)

```python
# ============================================
# PYDANTIC SCHEMAS FOR STRUCTURED OUTPUTS
# ============================================

class RetrievalVerdict(BaseModel):
    """Evaluator output: Quality assessment of retrieved docs"""
    verdict: Literal["correct", "incorrect", "ambiguous"] = Field(
        description="Quality verdict for retrieved documents"
    )
    confidence: float = Field(ge=0, le=1, description="Confidence in verdict")
    reasoning: str = Field(description="Why this verdict was given")
    relevant_chunks: List[int] = Field(default_factory=list, description="Indices of relevant chunks")

class RefinedKnowledge(BaseModel):
    """Refiner output: Cleaned, relevant knowledge strips"""
    strips: List[str] = Field(description="Filtered, relevant text strips from docs")
    reasoning: str = Field(description="What was filtered out and why")

class ExternalKnowledge(BaseModel):
    """Web search refiner output"""
    strips: List[str] = Field(description="Refined web search results")
    sources: List[str] = Field(description="Source URLs")
    reasoning: str = Field(description="Filtering rationale")

class EvaluationDecision(BaseModel):
    """Final decision after evaluation"""
    action: Literal["generate", "web_search", "hybrid"] = Field(
        description="Next action to take"
    )
    reasoning: str = Field(description="Why this action")
```

### 3.3 State Definition

```python
# ============================================
# STATE DEFINITION
# ============================================

from typing import TypedDict, Annotated
from langgraph.graph import add_messages

class CRAGState(TypedDict):
    # Input
    query: str
    user_id: str
    
    # Retrieval
    retrieved_docs: List[Document]
    chunk_scores: List[float]  # Similarity scores
    
    # Evaluation
    verdict: Optional[str]  # correct/incorrect/ambiguous
    confidence: float
    eval_reasoning: str
    relevant_chunk_indices: List[int]
    
    # Knowledge (Internal)
    refined_strips: List[str]  # Refined internal knowledge
    
    # Knowledge (External - Web Search)
    web_results: List[dict]
    external_strips: List[str]
    
    # Generation
    final_answer: str
    
    # Metadata
    messages: Annotated[list, add_messages]
```

### 3.4 Document Loading & Vector Store Setup

```python
# ============================================
# DOCUMENT LOADING & VECTOR STORE
# ============================================

def load_documents(pdf_paths: List[str]) -> List[Document]:
    """Load and split PDF documents"""
    all_docs = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        all_docs.extend(docs)
    return all_docs

def create_vector_store(docs: List[Document], persist_path: str = "crag_faiss"):
    """Create FAISS vector store with embeddings"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(persist_path)
    return vectorstore

# Usage
pdf_paths = [
    "books/Hands_On_ML.pdf",
    "books/Deep_Learning.pdf", 
    "books/Pattern_Recognition.pdf"
]
docs = load_documents(pdf_paths)
vectorstore = create_vector_store(docs)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
```

### 3.5 Node 1: Retrieval

```python
# ============================================
# NODE 1: RETRIEVAL
# ============================================

def retrieve_node(state: CRAGState) -> CRAGState:
    """Retrieve top-k documents from vector store"""
    query = state["query"]
    
    # Retrieve with scores
    docs_with_scores = vectorstore.similarity_search_with_score(state["query"], k=5)
    
    retrieved_docs = [doc for doc, score in docs_with_scores]
    chunk_scores = [score for doc, score in docs_with_scores]
    
    print(f"🔍 Retrieved {len(retrieved_docs)} docs for: {query}")
    for i, (doc, score) in enumerate(zip(retrieved_docs, chunk_scores)):
        print(f"  Chunk {i}: Score={score:.4f} | {doc.page_content[:80]}...")
    
    return {
        "retrieved_docs": retrieved_docs,
        "chunk_scores": chunk_scores
    }
```

### 3.6 Node 2: Retrieval Evaluator (Core Innovation)

```python
# ============================================
# NODE 2: RETRIEVAL EVALUATOR (LLM-based)
# ============================================

# Evaluator LLM with structured output
eval_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(RetrievalVerdict)

EVALUATOR_PROMPT = """You are a retrieval quality evaluator. Assess if the retrieved documents can answer the user's query.

QUERY: {query}

RETRIEVED DOCUMENTS:
{formatted_docs}

EVALUATION CRITERIA:
- CORRECT: Documents directly contain information to answer the query
- INCORRECT: Documents are irrelevant, off-topic, or cannot answer the query
- AMBIGUOUS: Partial relevance - some useful info but incomplete or mixed

Return structured verdict with confidence (0-1) and reasoning."""

def format_docs_for_eval(docs: List[Document]) -> str:
    """Format docs for evaluator prompt"""
    formatted = []
    for i, doc in enumerate(docs):
        formatted.append(f"CHUNK {i} (Score: {score:.4f}):\n{doc.page_content[:500]}...")
    return "\n\n---\n\n".join(formatted)

async def evaluate_node(state: CRAGState) -> CRAGState:
    """Evaluate retrieval quality using LLM"""
    query = state["query"]
    docs = state["retrieved_docs"]
    scores = state["chunk_scores"]
    
    # Format for evaluator
    formatted_docs = format_docs_for_eval(docs)
    
    # Evaluate
    prompt = EVALUATOR_PROMPT.format(
        query=query,
        formatted_docs=formatted_docs
    )
    
    result = await eval_llm.ainvoke([
        SystemMessage(content=prompt),
        HumanMessage(content=f"Query: {query}")
    ])
    
    verdict = result.verdict
    confidence = result.confidence
    reasoning = result.reasoning
    relevant_indices = result.relevant_chunks
    
    print(f"📊 EVALUATION: {verdict.upper()} (confidence: {confidence:.2f})")
    print(f"   Reasoning: {reasoning}")
    if relevant_indices:
        print(f"   Relevant chunks: {relevant_indices}")
    
    return {
        "verdict": verdict,
        "confidence": confidence,
        "eval_reasoning": reasoning,
        "relevant_chunk_indices": relevant_indices
    }
```

### 3.7 Node 3: Knowledge Refinement (Internal)

```python
# ============================================
# NODE 3: KNOWLEDGE REFINEMENT (Internal Docs)
# ============================================

# Refiner LLM with structured output
refiner_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(RefinedKnowledge)

REFINER_PROMPT = """You are a knowledge refiner. Extract ONLY the relevant information from retrieved documents that helps answer the query.

QUERY: {query}

RETRIEVED DOCUMENTS:
{formatted_docs}

RELEVANT CHUNK INDICES: {relevant_indices}

TASK:
1. Extract only the relevant sentences/strips from the relevant chunks
2. Discard irrelevant, redundant, or noisy information
3. Preserve key facts, numbers, definitions, and relationships
4. Return clean, concise knowledge strips

Return structured list of refined knowledge strips."""

async def refine_internal_node(state: CRAGState) -> CRAGState:
    """Refine internal retrieved documents"""
    query = state["query"]
    docs = state["retrieved_docs"]
    relevant_indices = state.get("relevant_chunk_indices", list(range(len(docs))))
    
    # Format relevant docs
    relevant_docs = [docs[i] for i in relevant_indices if i < len(docs)]
    formatted = "\n\n".join([f"CHUNK {i}:\n{doc.page_content}" for i, doc in enumerate(relevant_docs)])
    
    # Refine
    prompt = REFINER_PROMPT.format(
        query=query,
        formatted_docs=formatted,
        relevant_indices=relevant_indices
    )
    
    result = await refiner_llm.ainvoke([
        SystemMessage(content=prompt),
        HumanMessage(content=f"Query: {query}")
    ])
    
    refined_strips = result.strips
    print(f"🔧 REFINED: {len(refined_strips)} knowledge strips extracted")
    for i, strip in enumerate(refined_strips[:3]):
        print(f"  Strip {i}: {strip[:100]}...")
    
    return {"refined_strips": refined_strips}
```

### 3.8 Node 4: Web Search Integration (Tavily)

```python
# ============================================
# NODE 4: WEB SEARCH (Tavily) + External Refinement
# ============================================

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# External refiner LLM
ext_refiner_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(ExternalKnowledge)

EXTERNAL_REFINER_PROMPT = """Refine web search results for query answering.

QUERY: {query}
WEB SEARCH RESULTS:
{web_results}

TASK:
1. Extract only relevant information from search results
2. Filter out ads, navigation, irrelevant content
5. Preserve factual claims with source attribution
6. Return clean knowledge strips with source URLs

Return structured external knowledge."""

async def web_search_node(state: CRAGState) -> CRAGState:
    """Perform web search via Tavily"""
    query = state["query"]
    
    print(f"🌐 WEB SEARCH: {query}")
    results = tavily_client.search(query, max_results=5)
    
    web_results = results.get("results", [])
    print(f"🌐 Found {len(web_results)} web results")
    
    # Refine web results
    formatted_web = "\n\n".join([
        f"SOURCE: {r['url']}\nCONTENT: {r['content'][:500]}..."
        for r in web_results
    ])
    
    prompt = EXTERNAL_REFINER_PROMPT.format(
        query=state["query"],
        web_results=formatted_web
    )
    
    ext_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(ExternalKnowledge)
    result = await ext_llm.ainvoke([
        SystemMessage(content=prompt),
        HumanMessage(content=f"Query: {state['query']}")
    ])
    
    print(f"🌐 EXTERNAL REFINED: {len(result.strips)} strips")
    
    return {
        "web_results": web_results,
        "external_strips": result.strips
    }
```

### 3.9 Node 5: Decision Router

```python
# ============================================
# NODE 5: DECISION ROUTER (Based on Verdict)
# ============================================

def route_after_eval(state: CRAGState) -> Literal["correct_path", "incorrect_path", "ambiguous_path"]:
    """Route based on evaluation verdict"""
    verdict = state.get("verdict", "ambiguous")
    confidence = state.get("confidence", 0.0)
    
    print(f"🚦 ROUTING: {verdict.upper()} (confidence: {confidence:.2f})")
    
    if verdict == "correct" and confidence > 0.7:
        return "correct_path"
    elif verdict == "incorrect":
        return "incorrect_path"
    else:  # ambiguous or low confidence
        return "ambiguous_path"
```

### 3.10 Node 6: Generation Nodes

```python
# ============================================
# NODE 6: GENERATION NODES
# ============================================

chat_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

CORRECT_GEN_PROMPT = """Answer the query using ONLY the provided refined knowledge.
Do not use external knowledge. Be accurate and concise.

QUERY: {query}
REFINED KNOWLEDGE:
{knowledge}

ANSWER:"""

INCORRECT_GEN_PROMPT = """Answer the query using the refined EXTERNAL knowledge from web search.
Cite sources. Be accurate.

QUERY: {query}
EXTERNAL KNOWLEDGE:
{knowledge}

ANSWER:"""

AMBIGUOUS_GEN_PROMPT = """Answer the query by combining INTERNAL and EXTERNAL knowledge.
Prioritize internal knowledge where available, supplement with external.
Cite external sources.

QUERY: {query}
INTERNAL KNOWLEDGE:
{internal_knowledge}
EXTERNAL KNOWLEDGE:
{external_knowledge}

ANSWER:"""

async def generate_correct(state: CRAGState) -> CRAGState:
    """Generate using refined internal knowledge"""
    knowledge = "\n\n".join(state.get("refined_strips", []))
    
    prompt = CORRECT_GEN_PROMPT.format(
        query=state["query"],
        knowledge=knowledge
    )
    
    response = await chat_llm.ainvoke([
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=prompt)
    ])
    
    return {"final_answer": response.content}

async def generate_incorrect(state: CRAGState) -> CRAGState:
    """Generate using web search knowledge"""
    knowledge = "\n\n".join(state.get("external_strips", []))
    
    prompt = INCORRECT_GEN_PROMPT.format(
        query=state["query"],
        knowledge=knowledge
    )
    
    response = await chat_llm.ainvoke([
        SystemMessage(content="You are a helpful assistant with web access."),
        HumanMessage(content=prompt)
    ])
    
    return {"final_answer": response.content}

async def generate_ambiguous(state: CRAGState) -> CRAGState:
    """Generate using hybrid knowledge"""
    internal = "\n\n".join(state.get("refined_strips", []))
    external = "\n\n".join(state.get("external_strips", []))
    
    prompt = AMBIGUOUS_GEN_PROMPT.format(
        query=state["query"],
        internal_knowledge=internal,
        external_knowledge=external
    )
    
    response = await chat_llm.ainvoke([
        SystemMessage(content="You are a helpful assistant with internal knowledge and web access."),
        HumanMessage(content=prompt)
    ])
    
    return {"final_answer": response.content}
```

---

## 4. Complete CRAG Graph Assembly

```python
# ============================================
# COMPLETE CRAG GRAPH ASSEMBLY
# ============================================

def build_crag_graph():
    """Build the complete CRAG workflow"""
    
    graph = StateGraph(CRAGState)
    
    # Add nodes
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("refine_internal", refine_internal_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("generate_correct", generate_correct)
    graph.add_node("generate_incorrect", generate_incorrect)
    graph.add_node("generate_ambiguous", generate_ambiguous)
    
    # Edges
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "evaluate")
    
    # Conditional routing after evaluation
    graph.add_conditional_edges(
        "evaluate",
        route_after_eval,
        {
            "correct_path": "refine_internal",
            "incorrect_path": "web_search",
            "ambiguous_path": "refine_internal"  # Refine internal first, then web search
        }
    )
    
    # Correct path: Refine internal → Generate
    graph.add_edge("refine_internal", "generate_correct")
    graph.add_edge("generate_correct", END)
    
    # Incorrect path: Web search → Generate
    graph.add_edge("web_search", "generate_incorrect")
    graph.add_edge("generate_incorrect", END)
    
    # Ambiguous path: Refine internal → Web search → Generate hybrid
    graph.add_edge("refine_internal", "web_search")  # Also do web search
    graph.add_edge("web_search", "generate_ambiguous")
    graph.add_edge("generate_ambiguous", END)
    
    # Compile
    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    
    return app

# Build and test
crag_app = build_crag_graph()
```

---

## 5. Testing the CRAG System

```python
# ============================================
# TESTING CRAG
# ============================================

async def test_crag():
    """Test CRAG with various query types"""
    
    config = {"configurable": {"thread_id": "crag-test-1", "user_id": "test-user"}}
    
    test_cases = [
        # CORRECT: Query covered by internal docs
        {
            "query": "What is the bias-variance tradeoff?",
            "expected_verdict": "correct",
            "description": "Covered in ML books"
        },
        # INCORRECT: Query NOT covered by internal docs
        {
            "query": "What is the latest GPT-5 release date?",
            "expected_verdict": "incorrect",
            "description": "Not in ML books - needs web search"
        },
        # AMBIGUOUS: Partial coverage
        {
            "query": "Explain transformer architecture attention mechanism",
            "expected_verdict": "ambiguous",
            "description": "Partially in books, but recent advances missing"
        },
    ]
    
    for test in test_cases:
        print(f"\n{'='*60}")
        print(f"TEST: {test['description']}")
        print(f"QUERY: {test['query']}")
        print(f"EXPECTED: {test['expected_verdict']}")
        print(f"{'='*60}")
        
        config = {"configurable": {"thread_id": f"test-{uuid.uuid4().hex[:8]}"}}
        
        result = await crag_app.ainvoke({
            "query": test["query"],
            "user_id": "test-user",
            "messages": [HumanMessage(test["query"])]
        }, config=config)
        
        print(f"VERDICT: {result.get('verdict', 'unknown')}")
        print(f"CONFIDENCE: {result.get('confidence', 0):.2f}")
        print(f"ANSWER: {result.get('final_answer', 'No answer')[:200]}...")
        print(f"REASONING: {result.get('eval_reasoning', 'N/A')}")

# Run tests
# import asyncio
# asyncio.run(test_crag())
```

---

## 6. Handling Ambiguity: Hybrid Approach

```python
# ============================================
# AMBIGUOUS CASE: MERGING INTERNAL + EXTERNAL
# ============================================

HYBRID_GENERATION_PROMPT = """Answer by combining INTERNAL knowledge (from your documents) and EXTERNAL knowledge (from web search).

GUIDELINES:
1. Use internal knowledge as primary when available
2. Supplement with external knowledge for gaps/updates
3. Clearly distinguish: "According to our documents..." vs "According to recent sources..."
3. Cite external sources with URLs
4. If internal and external conflict, note the discrepancy

QUERY: {query}

INTERNAL KNOWLEDGE (from your documents):
{internal_knowledge}

EXTERNAL KNOWLEDGE (from web search):
{external_knowledge}

ANSWER:"""

async def generate_hybrid(state: CRAGState) -> CRAGState:
    """Generate answer combining internal + external knowledge"""
    
    internal = "\n\n".join(state.get("refined_strips", []))
    external = "\n\n".join(state.get("external_strips", []))
    
    prompt = HYBRID_GENERATION_PROMPT.format(
        query=state["query"],
        internal_knowledge=internal or "No relevant internal knowledge found.",
        external_knowledge=external or "No external search performed."
    )
    
    response = await chat_llm.ainvoke([
        SystemMessage(content="You are a knowledgeable assistant with access to internal documents and web search."),
        HumanMessage(content=prompt)
    ])
    
    return {"final_answer": response.content}
```

---

## 7. Query Rewriting for Better Search

```python
# ============================================
# QUERY REWRITING (Improve Web Search)
# ============================================

rewriter_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

REWRITE_PROMPT = """Rewrite the user query for optimal web search.

ORIGINAL QUERY: {query}

CONTEXT: The internal document search was insufficient. We need to search the web.

RULES:
1. Make query more specific and searchable
2. Add relevant technical terms
3. Remove conversational filler
4. Focus on factual information needs
5. Keep it concise (under 10 words ideal)

REWRITTEN QUERY:"""

async def rewrite_query(query: str) -> str:
    """Rewrite query for better web search"""
    prompt = REWRITE_PROMPT.format(query=query)
    response = await rewriter_llm.ainvoke([
        SystemMessage(content="You are a query optimization expert."),
        HumanMessage(content=prompt)
    ])
    rewritten = response.content.strip()
    print(f"🔄 QUERY REWRITTEN: '{query}' → '{rewritten}'")
    return rewritten
```

---

## 8. Evaluation Metrics & Testing

```python
# ============================================
# EVALUATION FRAMEWORK
# ============================================

class CRAGEvaluator:
    """Evaluate CRAG system quality"""
    
    def __init__(self, app):
        self.app = app
    
    async def evaluate_accuracy(self, test_cases: List[dict]) -> dict:
        """Evaluate answer accuracy"""
        correct = 0
        total = len(test_cases)
        details = []
        
        for case in test_cases:
            result = await self.app.ainvoke({
                "query": case["query"],
                "user_id": "eval-user"
            }, config={"configurable": {"thread_id": f"eval-{uuid.uuid4().hex[:8]}"}})
            
            # Simple check: does answer contain expected keywords?
            answer = result.get("final_answer", "").lower()
            expected = [kw.lower() for kw in case.get("expected_keywords", [])]
            found = sum(1 for kw in expected if kw in answer)
            
            is_correct = found >= len(expected) * 0.7  # 70% threshold
            if is_correct:
                correct += 1
            
            details.append({
                "query": case["query"],
                "verdict": result.get("verdict"),
                "expected": test["expected_verdict"],
                "correct": is_correct,
                "keywords_found": f"{found}/{len(expected)}"
            })
        
        accuracy = correct / total if total > 0 else 0
        return {"accuracy": accuracy, "details": details}
    
    async def evaluate_retrieval_quality(self, test_cases: List[dict]) -> dict:
        """Evaluate retrieval evaluation accuracy"""
        # Compare predicted verdict vs ground truth
        pass
    
    async def evaluate_latency(self, test_cases: List[dict]) -> dict:
        """Measure end-to-end latency"""
        import time
        latencies = []
        
        for case in test_cases:
            start = time.time()
            await self.app.ainvoke({
                "query": case["query"],
                "user_id": "latency-test"
            }, config={"configurable": {"thread_id": f"latency-{uuid.uuid4().hex[:8]}"}})
            latencies.append(time.time() - start)
        
        return {
            "avg_latency": sum(latencies) / len(latencies),
            "p95_latency": sorted(latencies)[int(len(latencies) * 0.95)],
            "max_latency": max(latencies)
        }
```

---

## 9. Quick Reference: CRAG Cheat Sheet

```python
# ============================================
# CRAG QUICK REFERENCE
# ============================================

# THREE VERDICTS
# ──────────────
# CORRECT:     Internal docs answer query → Generate directly
# INCORRECT:   Internal docs irrelevant → Web search → Refine → Generate  
# AMBIGUOUS:   Partial relevance → Internal + External → Hybrid generate

# KEY NODES
# ─────────
# retrieve      → Vector DB similarity search (k=5)
# evaluate      → LLM judges retrieval quality (structured output)
# refine_internal → LLM extracts relevant strips from docs
# web_search    → Tavily API search + external refiner
# generate_*    → Context-aware answer generation

# STATE KEYS
# ──────────
# query, retrieved_docs, chunk_scores
# verdict, confidence, eval_reasoning
# refined_strips, external_strips
# final_answer

# ROUTING LOGIC
# ─────────────
if verdict == "correct" and confidence > 0.7:
    route → refine_internal → generate_correct
elif verdict == "incorrect":
    route → web_search → generate_incorrect
else:  # ambiguous
    route → refine_internal → web_search → generate_ambiguous

# CRAG vs TRADITIONAL RAG
# ───────────────────────
# Traditional: Retrieve → Generate (blind trust)
# CRAG:        Retrieve → Evaluate → [Correct/Incorrect/Ambiguous] → Corrective Action → Generate

# DEPENDENCIES
# ────────────
# pip install langgraph langchain-openai langchain-community tavily-python
# pip install faiss-cpu sentence-transformers

# ENV VARS
# ──────────
# OPENAI_API_KEY=...
# TAVILY_API_KEY=...
```

---

## 10. Common Pitfalls & Solutions

| Pitfall | Cause | Solution |
|---------|-------|----------|
| **Evaluator always says "correct"** | Prompt too lenient | Tighten criteria, add few-shot examples |
| **Evaluator always says "incorrect"** | Prompt too strict | Relax criteria, lower confidence threshold |
| **Web search returns garbage** | No refinement | Implement external refiner with filtering |
| **Slow latency** | Sequential nodes | Parallelize where possible (e.g., refine + web search) |
| **High cost** | Too many LLM calls | Cache evaluations, use smaller models for refiner |
| **Hallucination persists** | Poor refinement | Improve refiner prompts, add citation requirements |

---

## 11. Key Takeaways

| Concept | Essence |
|---------|---------|
| **Problem** | Traditional RAG blindly trusts retrieval → hallucinations |
| **Solution** | CRAG evaluates retrieval quality first, then applies corrective actions |
| **Three Cases** | Correct (use docs), Incorrect (web search), Ambiguous (hybrid) |
| **Core Components** | Retrieval Evaluator, Knowledge Refiner, Web Search, Hybrid Generator |
| **Two-LLM Pattern** | Evaluator LLM (structured) + Chat LLM (generation) |
| **Refinement** | Both internal (doc strips) and external (web results) |
| **Web Search** | Tavily API + external refiner for clean knowledge |
| **Production** | Structured outputs, proper routing, observability |
| **Key Benefit** | Robust answers even when internal knowledge is missing |

---

## 12. Resources & References

### Video & Paper
- **CampusX:** https://youtu.be/41XDn81nR5c (1:15:09)
- **Paper:** https://arxiv.org/pdf/2401.15884

### Official Documentation
- **LangGraph:** https://docs.langchain.com/oss/python/langgraph
- **Tavily API:** https://tavily.com/api
- **FAISS:** https://github.com/facebookresearch/faiss
