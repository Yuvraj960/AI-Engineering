# LangGraph Lecture 13: Implementing Long-Term Memory

## 1. The Long-Term Memory Problem

### 1.1 Why Long-Term Memory?

> **Short-term memory** = Conversation history within ONE session/thread
> **Long-term memory** = Knowledge PERSISTED across sessions, threads, and time

```
THE LONG-TERM MEMORY PROBLEM:
─────────────────────────────────────────────────────────────────────────────
USER INTERACTIONS ACROSS THREADS:
─────────────────────────────────
Thread 1 (Technical):  "I'm a Python programmer, prefer FastAPI"
    │
Thread 2 (Travel):     "Planning to move to Mumbai in 2 months"
    │
Thread 3 (Philosophy): "I'm interested in spirituality, meditation"
    │
    ▼
WITHOUT LONG-TERM MEMORY:
Each thread is isolated. LLM forgets everything between threads.
    ▼
WITH LONG-TERM MEMORY:
Cross-thread knowledge persists → Personalized responses!
    │
    ▼
EXAMPLE:
User: "Write a Fibonacci generator"
LLM checks memory → Finds "prefers Python" → Generates Python code ✅
```

### 1.2 How Long-Term Memory Works

```
LONG-TERM MEMORY FLOW:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│  EVERY USER MESSAGE TRIGGERS TWO PARALLEL OPERATIONS:                   │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  1. MEMORY EXTRACTION (Background)                                      │
│     User message → Memory LLM → Extract structured facts                │
│     → Deduplicate → Store in persistent memory store                    │
│                                                                         │
│  2. RESPONSE GENERATION (Foreground)                                    │
│     User message → Query memory store → Get relevant facts              │
│     → Chat LLM with context → Personalized response                     │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. LangGraph Memory Store Architecture

### 2.1 BaseStore Abstract Class

> **BaseStore** = Abstract base class defining the memory store interface

```
BASESTORE INTERFACE:
─────────────────────────────────────────────────────────────────────────────
class BaseStore(ABC):
    @abstractmethod
    async def aput(namespace: tuple, key: str, value: dict) -> None:
        """Create or update a memory"""
    
    @abstractmethod
    async def aget(namespace: tuple, key: str) -> Optional[dict]:
        """Retrieve a specific memory by key"""
    
    @abstractmethod
    async def adelete(namespace: tuple, key: str) -> None:
        """Delete a memory"""
    
    @abstractmethod
    async def asearch(
        namespace: tuple, 
        query: str, 
        k: int = 10,
        filter: Optional[dict] = None
    ) -> List[SearchResult]:
        """Semantic search for relevant memories"""
```

### 2.2 Store Implementations

| Store Class | Backend | Use Case | Persistence |
|-------------|---------|----------|-------------|
| **InMemoryStore** | RAM | Development/Prototyping | ❌ Lost on restart |
| **PostgresStore** | PostgreSQL | Production | ✅ Full persistence |
| **RedisStore** | Redis | Production (High throughput) | ✅ Full persistence |

```
STORE HIERARCHY:
─────────────────────────────────────────────────────────────────────────────
BaseStore (Abstract)
├── InMemoryStore     → RAM, dev only
├── PostgresStore     → PostgreSQL, production
└── RedisStore        → Redis, production (high perf)
```

---

## 3. Memory Data Models (Pydantic)

### 3.1 Memory Schema

```python
# ============================================
# MEMORY DATA MODELS (Pydantic)
# ============================================

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum

class MemoryType(str, Enum):
    """Types of long-term memories"""
    PREFERENCE = "preference"      # User preferences (language, style, etc.)
    FACT = "fact"                  # Factual information (name, job, location)
    GOAL = "goal"                  # User goals, intentions
    CONTEXT = "context"            # Situational context (projects, travel plans)
    SKILL = "skill"                # Skills, expertise
    RELATIONSHIP = "relationship"  # People, connections

class Memory(BaseModel):
    """Structured long-term memory"""
    id: str = Field(description="Unique memory ID")
    type: MemoryType = Field(description="Category of memory")
    content: str = Field(description="The actual memory content")
    confidence: float = Field(ge=0, le=1, description="Confidence in extraction")
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    source_thread: str = Field(description="Thread where memory was created")
    tags: List[str] = Field(default_factory=list, description="Searchable tags")

class ExtractedMemories(BaseModel):
    """LLM output for memory extraction"""
    memories: List[Memory] = Field(description="List of extracted memories")
    reasoning: str = Field(description="Why these memories were extracted")

class RelevantMemories(BaseModel):
    """LLM output for memory retrieval"""
    memories: List[Memory] = Field(description="Memories relevant to current query")
    reasoning: str = Field(description="Why these memories are relevant")
```

### 3.2 Deduplication Models

```python
# ============================================
# DEDUPLICATION MODELS
# ============================================

class DuplicateCheck(BaseModel):
    """Check if new memory duplicates existing"""
    is_duplicate: bool = Field(description="Whether memory already exists")
    existing_memory_id: Optional[str] = Field(description="ID of existing memory if duplicate")
    reason: str = Field(description="Why it's considered duplicate/unique")

class MergeDecision(BaseModel):
    """Decision for handling duplicates"""
    action: str = Field(description="replace, merge, or keep_both")
    merged_content: Optional[str] = Field(description="Merged content if merging")
    reason: str = Field(description="Reasoning for decision")
```

---

## 4. Core Implementation: In-Memory Store (Development)

### 4.1 Basic Store Setup

```python
# ============================================
# LONG-TERM MEMORY: IN-MEMORY STORE (Development)
# ============================================

from langgraph.store.memory import InMemoryStore
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import TypedDict, Annotated, List, Optional
from langgraph.graph import add_messages
from datetime import datetime
import uuid

# 1. STORE SETUP
store = InMemoryStore()  # RAM-based, for development only

# 2. LLMs - TWO SEPARATE LLMs
# LLM 1: Memory Extraction (structured output)
memory_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(ExtractedMemories)

# LLM 2: Chat (generates responses)
chat_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 3. NAMESPACE STRATEGY
# (namespace, key) → value
# Namespaces: ("user", "user-123"), ("preferences", "user-123"), etc.

def get_user_namespace(user_id: str) -> tuple:
    """Standard namespace for user memories"""
    return ("memories", user_id)

# 3. STATE
class LongTermMemoryState(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str

# 4. NODE 1: MEMORY EXTRACTION (Runs on EVERY user message)
async def remember_node(state: LongTermMemoryState):
    """Extract and store memories from user message"""
    user_message = state["messages"][-1].content if state["messages"] else ""
    user_id = state["user_id"]
    
    if not user_message or isinstance(state["messages"][-1], AIMessage):
        return {}  # Only process user messages
    
    # Prompt for memory extraction
    extraction_prompt = f"""Extract structured memories from this user message.
    User ID: {user_id}
    Message: {user_message}
    
    Look for:
    - Preferences (language, style, tools, frameworks)
    - Facts (name, job, location, skills)
    - Goals (projects, learning objectives)
    - Context (current projects, travel plans, relationships)
    
    Return structured memories with type, content, confidence, and tags."""
    
    # Extract memories
    result = await memory_llm.ainvoke([
        SystemMessage(content=extraction_prompt),
        HumanMessage(content=user_message)
    ])
    
    # Store each memory with deduplication
    namespace = get_user_namespace(user_id)
    for memory in result.memories:
        memory_id = str(uuid.uuid4())
        memory_data = memory.model_dump()
        memory_data["id"] = memory_id
        
        # Check for duplicates (simplified - in production use semantic search)
        existing = await store.asearch(namespace, query=memory.content, k=5)
        is_duplicate = any(
            e.value.get("content", "").lower() == memory.content.lower() 
            for e in existing
        )
        
        if not is_duplicate:
            await store.aput(namespace, memory_id, memory_data)
            print(f"💾 Stored memory: {memory.type} - {memory.content[:50]}...")
    
    return {}

# 2. NODE 2: CHAT NODE (Uses relevant memories)
async def chat_node(state: LongTermMemoryState):
    """Generate response using relevant long-term memories"""
    user_message = state["messages"][-1].content if state["messages"] else ""
    user_id = state["user_id"]
    
    # 1. QUERY RELEVANT MEMORIES
    namespace = get_user_namespace(user_id)
    search_results = await store.asearch(
        namespace, 
        query=user_message, 
        k=5
    )
    
    relevant_memories = [r.value for r in search_results]
    
    # 2. BUILD CONTEXT WITH MEMORIES
    context_parts = []
    if relevant_memories:
        memory_context = "\n".join([
            f"- [{m['type']}] {m['content']} (confidence: {m['confidence']})"
            for m in relevant_memories
        ])
        context_parts.append(f"RELEVANT USER MEMORIES:\n{memory_context}")
    
    # 3. SYSTEM PROMPT WITH PERSONALIZATION
    system_prompt = f"""You are a helpful AI assistant with long-term memory.
    Use the provided memories to personalize your responses naturally.
    Don't explicitly mention "I remember" unless relevant.
    Just use the knowledge to tailor your tone, examples, and assumptions.
    
    {chr(10).join(context_parts) if context_parts else "No relevant memories found."}"""
    
    # 4. GENERATE RESPONSE
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = await chat_llm.ainvoke(messages)
    
    return {"messages": [response]}

# 3. GRAPH
graph = StateGraph(LongTermMemoryState)
graph.add_node("remember", remember_node)
graph.add_node("chat", chat_node)

graph.add_edge(START, "remember")
graph.add_edge("remember", "chat")
graph.add_edge("chat", END)

# COMPILE
checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer, store=store)

# 5. TEST
config = {"configurable": {"thread_id": "ltm-test-1", "user_id": "user-123"}}

test_messages = [
    "Hi, I'm Nitesh and I teach AI on YouTube",
    "I prefer Python for programming",
    "Explain GenAI simply",
    "Write a Fibonacci generator",
    "What programming language should I use?"
]

for msg in test_messages:
    print(f"\n👤 User: {msg}")
    result = app.invoke({"messages": [HumanMessage(msg)], "user_id": "user-123"}, config=config)
    print(f"🤖 Bot: {result['messages'][-1].content[:100]}...")
    
    # Check stored memories
    namespace = ("memories", "user-123")
    memories = await store.asearch(namespace, "", k=10)
    print(f"💾 Stored memories: {len(memories)}")
    for m in memories:
        print(f"   - [{m.value['type']}] {m.value['content'][:60]}...")
```

---

## 5. Production Implementation: PostgreSQL Store

### 5.1 Setup

```python
# ============================================
# PRODUCTION: POSTGRES STORE
# ============================================

from langgraph.store.postgres import PostgresStore
from langgraph.checkpoint.postgres import PostgresSaver
import os

# Connection
POSTGRES_CONN = os.getenv(
    "POSTGRES_CONN", 
    "postgresql://langgraph:langgraph@localhost:5432/langgraph_memory"
)

# 1. STORE (Long-term memory)
store = PostgresStore.from_conn_string(POSTGRES_CONN)

# Initialize tables (run once)
PostgresStore.setup_tables(POSTGRES_CONN)

# 2. CHECKPOINTER (Short-term memory)
checkpointer = PostgresSaver.from_conn_string(POSTGRES_CONN)
PostgresSaver.setup_tables(POSTGRES_CONN)

# 3. COMPILE WITH BOTH
app = graph.compile(checkpointer=checkpointer, store=store)
```

### 5.2 Table Structure

```sql
-- Tables created by PostgresStore
-- 
-- store namespace: (namespace_1, namespace_2, ..., key) → value (JSONB)
-- Indexes on namespace prefix for fast prefix search
-- Vector embeddings stored for semantic search (pgvector extension)

-- Example records:
-- namespace: ('memories', 'user-123')
-- key: 'uuid-123'
-- value: {"id": "uuid-123", "type": "preference", "content": "prefers Python", ...}
-- embedding: [0.1, 0.3, -0.2, ...]  -- for semantic search
```

---

## 6. Advanced Patterns

### 6.1 Deduplication with Semantic Search

```python
# ============================================
# SMART DEDUPLICATION
# ============================================

async def store_memory_smart(namespace: tuple, memory: Memory, store):
    """Store memory with semantic deduplication"""
    
    # Search for similar existing memories
    similar = await store.asearch(
        namespace, 
        query=memory.content, 
        k=5
    )
    
    for existing in similar:
        existing_mem = existing.value
        # Check similarity (could use embedding similarity)
        if existing_mem["content"].lower() == memory.content.lower():
            return {"action": "duplicate", "existing_id": existing.key}
        
        # Semantic similarity check (if embeddings available)
        # similarity = cosine_similarity(memory.embedding, existing_mem.embedding)
        # if similarity > 0.95:
        #     return {"action": "duplicate", "existing_id": existing.key}
    
    # No duplicate found - store new
    memory_id = str(uuid.uuid4())
    await store.aput(namespace, memory_id, memory.model_dump())
    return {"action": "stored", "id": memory_id}
```

### 6.2 Memory Consolidation (Background Job)

```python
# ============================================
# MEMORY CONSOLIDATION: Merge similar memories
# ============================================

async def consolidate_memories(user_id: str, store):
    """Periodically merge similar/duplicate memories"""
    namespace = ("memories", user_id)
    
    # Get all memories
    all_memories = []
    async for item in store.alist(namespace, limit=1000):
        all_memories.append(item)
    
    if len(all_memories) < 10:
        return  # Not enough to consolidate
    
    # Group by type
    by_type = {}
    for item in all_memories:
        mtype = item.value.get("type", "unknown")
        if mtype not in by_type:
            by_type[mtype] = []
        by_type[mtype].append(item)
    
    # For each type, find and merge duplicates
    for mtype, memories in by_type.items():
        if len(memories) < 2:
            continue
        
        # Use LLM to identify duplicates and merge
        merge_prompt = f"""These are {mtype} memories. Identify duplicates and provide merged versions:
        {json.dumps([m.value for m in memories], indent=2)}
        
        Return JSON with merges: {{"merges": [{{"ids": ["id1", "id2"], "merged_content": "..."}}]}}"""
        
        # In production: call LLM, parse merges, execute updates
        pass
```

### 6.3 Memory TTL & Archival

```python
# ============================================
# MEMORY LIFECYCLE MANAGEMENT
# ============================================

class MemoryWithTTL(BaseModel):
    """Memory with expiration"""
    id: str
    type: MemoryType
    content: str
    confidence: float
    created_at: datetime
    expires_at: Optional[datetime] = None
    access_count: int = 0
    last_accessed: Optional[datetime] = None

async def enforce_ttl(store, namespace: tuple):
    """Remove expired memories"""
    all_items = []
    async for item in store.alist(namespace, limit=10000):
        mem = MemoryWithTTL(**item.value)
        if mem.expires_at and mem.expires_at < datetime.now():
            await store.adelete(namespace, item.key)
            print(f"🗑️ Expired memory deleted: {mem.content[:50]}")

async def decay_confidence(store, namespace: tuple):
    """Decay confidence of old, unused memories"""
    all_items = []
    async for item in store.alist(namespace, limit=10000):
        mem = MemoryWithTTL(**item.value)
        days_old = (datetime.now() - mem.created_at).days
        if days_old > 30 and mem.access_count < 2:
            # Decay confidence
            mem.confidence *= 0.95
            mem.updated_at = datetime.now()
            await store.aput(namespace, item.key, mem.model_dump())
```

---

## 7. Memory Retrieval Strategies

### 7.1 Context-Aware Retrieval

```python
# ============================================
# ADVANCED RETRIEVAL STRATEGIES
# ============================================

async def retrieve_memories_advanced(
    store, 
    namespace: tuple, 
    query: str, 
    k: int = 10,
    strategy: str = "hybrid"
) -> List[dict]:
    """
    Retrieval strategies:
    - semantic: Pure embedding similarity
    - keyword: BM25/text matching
    - hybrid: Combine both (recommended)
    - temporal: Favor recent memories
    - typed: Filter by memory type
    """
    
    if strategy == "semantic":
        return await store.asearch(namespace, query, k=k)
    
    elif strategy == "hybrid":
        # Semantic search
        semantic_results = await store.asearch(namespace, query, k=k*2)
        
        # Keyword filter (simple)
        query_words = set(query.lower().split())
        for r in semantic_results:
            content_words = set(r.value.get("content", "").lower().split())
            overlap = len(query_words & content_words)
            r.score = r.score * 0.7 + (overlap / len(query_words)) * 0.3
        
        # Re-rank and return top k
        semantic_results.sort(key=lambda x: x.score, reverse=True)
        return semantic_results[:k]
    
    elif strategy == "typed":
        # Filter by type
        type_filter = {"type": "preference"}  # or "fact", "goal", etc.
        return await store.asearch(namespace, query, k=k, filter=type_filter)
    
    return await store.asearch(namespace, query, k=k)
```

### 7.2 Memory-Aware Response Generation

```python
# ============================================
# PERSONALIZED RESPONSE GENERATION
# ============================================

PERSONALIZATION_PROMPT = """You are an AI assistant with long-term memory about the user.
Use the following memories to personalize your response naturally.

GUIDELINES:
1. Don't say "I remember" or "Based on your memory" unless asked
2. Use memories to tailor: tone, examples, assumptions, recommendations
3. If memory contradicts current query, gently clarify
4. If no relevant memories, respond normally without mentioning memory

RELEVANT MEMORIES:
{memories}

CURRENT MESSAGE: {user_message}
"""

async def generate_personalized_response(
    chat_llm, 
    user_message: str, 
    memories: List[dict]
) -> str:
    """Generate response using relevant memories"""
    
    if not memories:
        memory_text = "No relevant memories found."
    else:
        memory_text = "\n".join([
            f"• [{m['type']}] {m['content']} (confidence: {m['confidence']:.0%})"
            for m in memories
        ])
    
    prompt = PERSONALIZATION_PROMPT.format(
        memories=memory_text,
        user_message=user_message
    )
    
    response = await chat_llm.ainvoke([
        SystemMessage(content=prompt),
        HumanMessage(content=user_message)
    ])
    
    return response.content
```

---

## 8. Multi-User Memory Management

### 8.1 Namespace Strategy

```python
# ============================================
# MULTI-USER NAMESPACE DESIGN
# ============================================

class NamespaceManager:
    """Standardized namespace structure"""
    
    @staticmethod
    def user_memories(user_id: str) -> tuple:
        """All user memories"""
        return ("memories", user_id)
    
    @staticmethod
    def user_preferences(user_id: str) -> tuple:
        """User preferences only"""
        return ("preferences", user_id)
    
    @staticmethod
    def user_episodes(user_id: str) -> tuple:
        """Episodic memories (conversations, events)"""
        return ("episodes", user_id)
    
    @staticmethod
    def project_knowledge(project_id: str) -> tuple:
        """Project-specific knowledge"""
        return ("projects", project_id)
    
    @staticmethod
    def domain_knowledge(domain: str) -> tuple:
        """Shared domain knowledge (e.g., "python", "marketing")"""
        return ("knowledge", domain)
    
    @staticmethod
    def session_temp(session_id: str) -> tuple:
        """Temporary session data (auto-expire)"""
        return ("temp", session_id)

# Usage
namespace = NamespaceManager.user_memories("user-123")
await store.aput(namespace, "key", {"data": "value"})
```

### 8.2 Cross-User Memory Sharing (Teams)

```python
# ============================================
# TEAM/ORGANIZATION MEMORY
# ============================================

async def share_memory_with_team(
    store, 
    memory: Memory, 
    team_id: str,
    shared_by: str
):
    """Share a memory with team namespace"""
    team_namespace = ("team_memories", team_id)
    memory_data = memory.model_dump()
    memory_data["shared_by"] = shared_by
    memory_data["shared_at"] = datetime.now().isoformat()
    
    await store.aput(team_namespace, memory.id, memory_data)

async def get_team_memories(store, team_id: str, query: str) -> List[dict]:
    """Search team-shared memories"""
    namespace = ("team_memories", team_id)
    return await store.asearch(namespace, query, k=10)
```

---

## 9. Observability & Evaluation

### 9.1 Memory Metrics

```python
# ============================================
# MEMORY OBSERVABILITY
# ============================================

from langsmith import traceable

@traceable(name="memory_extraction")
async def remember_node(state, store):
    # ... extraction logic ...
    return {"memories_extracted": len(result.memories)}

@traceable(name="memory_retrieval")
async def chat_node(state, store):
    # ... retrieval logic ...
    return {"memories_used": len(relevant_memories)}

# LangSmith automatically tracks:
# - Memories extracted per turn
# - Memories retrieved per query
# - Deduplication rate
# - Retrieval latency
# - Relevance scores
```

### 9.2 Memory Quality Evaluation

```python
# ============================================
# MEMORY QUALITY EVALUATION
# ============================================

async def evaluate_memory_quality(store, user_id: str):
    """Evaluate memory store quality"""
    namespace = ("memories", user_id)
    
    all_memories = []
    async for item in store.alist(namespace, limit=1000):
        all_memories.append(item.value)
    
    if not all_memories:
        return {"status": "empty"}
    
    # Metrics
    total = len(all_memories)
    by_type = {}
    avg_confidence = sum(m.get("confidence", 0) for m in all_memories) / total
    
    for m in all_memories:
        mtype = m.get("type", "unknown")
        by_type[mtype] = by_type.get(mtype, 0) + 1
    
    # Check for stale memories
    stale_count = sum(
        1 for m in all_memories 
        if (datetime.now() - datetime.fromisoformat(m["created_at"])).days > 90
        and m.get("access_count", 0) < 2
    )
    
    return {
        "total_memories": total,
        "by_type": by_type,
        "avg_confidence": avg_confidence,
        "stale_memories": stale_count,
        "health_score": "good" if avg_confidence > 0.7 and stale_count < total * 0.2 else "needs_attention"
    }
```

---

## 10. Complete Production System

### 10.1 Integrated Agent

```python
# ============================================
# COMPLETE PRODUCTION AGENT WITH LONG-TERM MEMORY
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.store.postgres import PostgresStore
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field
from typing import TypedDict, Annotated, List
from langgraph.graph import add_messages
from datetime import datetime
import uuid

# ────────────────────────────────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────────────────────────────────

POSTGRES_CONN = "postgresql://langgraph:langgraph@localhost:5432/langgraph_memory"

# ────────────────────────────────────────────────────────────────────────────
# STORE & CHECKPOINTER
# ────────────────────────────────────────────────────────────────────────────

store = PostgresStore.from_conn_string(POSTGRES_CONN)
checkpointer = PostgresSaver.from_conn_string(POSTGRES_CONN)

# ────────────────────────────────────────────────────────────────────────────
# MODELS & PROMPTS
# ────────────────────────────────────────────────────────────────────────────

class MemoryType(str, Enum):
    PREFERENCE = "preference"
    FACT = "fact"
    GOAL = "goal"
    CONTEXT = "context"
    SKILL = "skill"

class Memory(BaseModel):
    id: str
    type: MemoryType
    content: str
    confidence: float = Field(ge=0, le=1)
    created_at: datetime
    tags: List[str] = []

class ExtractedMemories(BaseModel):
    memories: List[Memory]
    reasoning: str

# LLMs
memory_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(ExtractedMemories)
chat_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# ────────────────────────────────────────────────────────────────────────────
# STATE
# ────────────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
    thread_id: str

# ────────────────────────────────────────────────────────────────────────────
# NODES
# ────────────────────────────────────────────────────────────────────────────

async def extract_memories(state: AgentState):
    """Extract and store memories from user message"""
    user_msg = state["messages"][-1]
    if isinstance(user_msg, AIMessage):
        return {}
    
    namespace = ("memories", state["user_id"])
    
    # Extract
    result = await memory_llm.ainvoke([
        SystemMessage(content="Extract structured memories from user message..."),
        HumanMessage(content=user_msg.content)
    ])
    
    # Store with deduplication
    for memory in result.memories:
        mem_id = str(uuid.uuid4())
        mem_data = memory.model_dump()
        mem_data["id"] = mem_id
        
        # Check duplicates
        existing = await store.asearch(namespace, query=memory.content, k=5)
        is_dup = any(e.value["content"].lower() == memory.content.lower() for e in existing)
        
        if not is_dup:
            await store.aput(namespace, mem_id, mem_data)
    
    return {}

async def retrieve_and_respond(state: AgentState):
    """Retrieve relevant memories and generate response"""
    user_msg = state["messages"][-1].content
    namespace = ("memories", state["user_id"])
    
    # Retrieve
    relevant = await store.asearch(namespace, query=user_msg, k=5)
    memories = [r.value for r in relevant]
    
    # Generate
    context = "\n".join([f"- [{m['type']}] {m['content']}" for m in memories]) if memories else "None"
    
    response = await chat_llm.ainvoke([
        SystemMessage(content=f"User memories:\n{context}"),
        *state["messages"]
    ])
    
    return {"messages": [response]}

# ────────────────────────────────────────────────────────────────────────────
# GRAPH
# ────────────────────────────────────────────────────────────────────────────

graph = StateGraph(AgentState)
graph.add_node("extract", extract_memories)
graph.add_node("respond", retrieve_and_respond)
graph.add_edge(START, "extract")
graph.add_edge("extract", "respond")
graph.add_edge("respond", END)

# ────────────────────────────────────────────────────────────────────────────
# COMPILE
# ────────────────────────────────────────────────────────────────────────────

app = graph.compile(checkpointer=checkpointer, store=store)

# ────────────────────────────────────────────────────────────────────────────
# USAGE
# ────────────────────────────────────────────────────────────────────────────

config = {"configurable": {"thread_id": "session-1", "user_id": "user-123"}}

# Session 1
await app.ainvoke({"messages": [HumanMessage("I'm a Python developer who loves FastAPI")]}, config=config)
await app.ainvoke({"messages": [HumanMessage("I'm building a REST API")]}, config=config)

# Session 2 (different thread, SAME USER - long-term memory works!)
config2 = {"configurable": {"thread_id": "session-2", "user_id": "user-123"}}
await app.ainvoke({"messages": [HumanMessage("What framework should I use?")]}, config=config2)
# Bot: "Since you prefer FastAPI and are building a REST API, I'd recommend FastAPI..."
```

---

## 11. Quick Reference: Long-Term Memory Cheat Sheet

```python
# ============================================
# LONG-TERM MEMORY QUICK REFERENCE
# ============================================

# STORE SETUP
from langgraph.store.memory import InMemoryStore          # Dev
from langgraph.store.postgres import PostgresStore        # Prod
from langgraph.store.redis import RedisStore              # Prod (high perf)

store = InMemoryStore()                                    # RAM
store = PostgresStore.from_conn_string("postgresql://...") # Persistent

# NAMESPACES
("memories", "user-123")           # User memories
("preferences", "user-123")        # User preferences
("episodes", "user-123")           # Episodic memories
("projects", "proj-1")             # Project knowledge
("knowledge", "python")            # Domain knowledge

# CRUD OPERATIONS
await store.aput(namespace, key, value)      # Create/Update
value = await store.aget(namespace, key)     # Read
await store.adelete(namespace, key)          # Delete
results = await store.asearch(namespace, query, k=10)  # Semantic search
results = await store.asearch(namespace, query, k=10, filter={"type": "preference"})  # Filtered

# LIST ALL
async for item in store.alist(namespace, limit=100):
    print(item.key, item.value)

# COMPILE WITH STORE
app = graph.compile(checkpointer=checkpointer, store=store)

# IN NODES
async def my_node(state, store):
    await store.aput(("ns", "key"), "subkey", {"data": "value"})
    value = await store.aget(("ns", "key"), "subkey")
    results = await store.asearch(("ns", "key"), "query", k=5)

# MEMORY EXTRACTION PROMPT
EXTRACTION_PROMPT = """Extract structured memories from user message.
Types: preference, fact, goal, context, skill
Return: memories with type, content, confidence (0-1), tags"""

# DEDUPLICATION
existing = await store.asearch(namespace, query=new_memory.content, k=5)
is_duplicate = any(e.value["content"].lower() == new_memory.content.lower() for e in existing)

# CONSOLIDATION (Background)
async def consolidate(store, namespace):
    all_mem = [m async for m in store.alist(namespace, limit=1000)]
    # Group by type, find semantic duplicates, merge

# TTL & DECAY
async def enforce_ttl(store, namespace):
    async for item in store.alist(namespace):
        if item.value.get("expires_at") and item.value["expires_at"] < datetime.now():
            await store.adelete(namespace, item.key)
```

---

## 12. Common Pitfalls & Solutions

| Pitfall | Cause | Solution |
|---------|-------|----------|
| **Memories not persisting** | Using `InMemoryStore` in production | Use `PostgresStore` or `RedisStore` |
| **Duplicate memories** | No deduplication | Implement semantic deduplication before `aput` |
| **Irrelevant retrieval** | Pure semantic search | Use hybrid search (semantic + keyword) |
| **Memory bloat** | No cleanup | Implement TTL, confidence decay, consolidation |
| **Cross-user leakage** | Shared namespace | Use user-specific namespaces: `("memories", user_id)` |
| **Slow retrieval** | No indexes | PostgreSQL: ensure vector indexes; limit `k` |
| **LLM ignores memories** | Poor prompt | Explicit personalization prompt with guidelines |
| **Memory extraction fails** | Unstructured output | Use `with_structured_output(PydanticModel)` |

---

## 13. Key Takeaways

| Concept | Essence |
|---------|---------|
| **Long-term Memory** | Persistent knowledge across sessions/threads |
| **Architecture** | BaseStore abstract → InMemoryStore/PostgresStore/RedisStore |
| **Two-LLM Pattern** | Memory LLM (extract) + Chat LLM (respond) |
| **Namespaces** | Hierarchical: `("memories", user_id)`, `("preferences", user_id)` |
| **Operations** | `aput`, `aget`, `adelete`, `asearch` (semantic), `alist` |
| **Deduplication** | Semantic search before `aput` |
| **Retrieval** | Hybrid search (semantic + keyword + filters) |
| **Production** | PostgresStore + PostgresSaver (checkpointer) |
| **Maintenance** | TTL, confidence decay, periodic consolidation |
| **Observability** | LangSmith traces for extraction/retrieval metrics |

---

## 14. Resources & References

### Videos
- **CampusX:** https://youtu.be/KrXBcokM3Tc

### Official Documentation
- **Store API:** https://docs.langchain.com/oss/python/langgraph/store
- **PostgresStore:** https://docs.langchain.com/oss/python/langgraph/store#postgresstore
- **InMemoryStore:** https://docs.langchain.com/oss/python/langgraph/store#inmemorystore
- **Persistence:** https://docs.langchain.com/oss/python/langgraph/persistence
