# LangGraph Lecture 12: Implementing Short-Term Memory

## 1. The Problem: LLMs Are Stateless

### 1.1 Why Memory Matters

> **"An LLM at inference is just a parameterized math function: y = f(x; θ)"**
> - `x` = user input (changes every call)
> - `θ` = model parameters (fixed after training)
> - **No memory between calls** — each invocation is independent

```
WITHOUT MEMORY:
─────────────────────────────────────────────────────────────────────────────
Turn 1: User: "Hi, I'm Alice"     → Bot: "Hello Alice!"
Turn 2: User: "What's my name?"   → Bot: "I don't know!" ❌

WITH SHORT-TERM MEMORY:
─────────────────────────────────────────────────────────────────────────────
Turn 1: User: "Hi, I'm Alice"     → Bot: "Hello Alice!" [STORED]
Turn 2: User: "What's my name?"   → Bot: "You're Alice!" ✅
```

### 1.2 Short-Term Memory = Conversation History

> **Short-term memory** = Maintaining conversation history within a session/thread so the LLM has context for the current turn.

```
SHORT-TERM MEMORY FLOW:
─────────────────────────────────────────────────────────────────────────────
Session Start (thread_id: "user-123")
    │
    ▼
Turn 1: User: "Hi"                    → Bot: "Hello!"     [History: 1 msg]
    │
    ▼
Turn 2: User: "I'm learning LangGraph" → Bot: "Great!"    [History: 3 msgs]
    │
    ▼
Turn 3: User: "What did I say?"       → Bot: "You said..." [History: 5 msgs]
    │
    ▼
Session End (or continues later with same thread_id)
```

---

## 2. LangGraph Short-Term Memory: Core Components

### 2.1 The Three Pillars

| Component | Purpose | Implementation |
|-----------|---------|----------------|
| **State** | Holds conversation history | `MessagesState` with `add_messages` reducer |
| **Checkpointer** | Persists state after each turn | `MemorySaver`, `SqliteSaver`, `PostgresSaver` |
| **Thread ID** | Isolates conversations | `config={"configurable": {"thread_id": "..."}}` |

### 2.2 How It Works

```
LANGGRAPH MEMORY ARCHITECTURE:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│  1. USER MESSAGE arrives                                                │
│  2. GRAPH INVOKED with thread_id                                        │
│  3. CHECKPOINTER loads previous state for thread_id                     │
│  4. STATE includes full conversation history                            │
│  5. LLM generates response WITH context                                 │
│  6. New state (history + response) saved to checkpointer                │
│  7. Next turn: Repeat from step 2                                       │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Implementation 1: In-Memory Checkpointer (Development)

### 3.1 Basic Setup

```python
# ============================================
# SHORT-TERM MEMORY: IN-MEMORY (Development)
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages

# 1. STATE: MessagesState provides 'messages' with add_messages reducer
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

# 2. LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 3. NODE
def chatbot(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# 4. GRAPH
graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

# 5. COMPILE WITH MEMORYSAVER (In-memory checkpointer)
checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

# 6. RUN WITH THREAD_ID
config = {"configurable": {"thread_id": "user-123-session-1"}}

# Turn 1
result = app.invoke({"messages": [HumanMessage("Hi, I'm Alice")]}, config=config)
print(result["messages"][-1].content)  # "Hello Alice!"

# Turn 2 - SAME thread_id = remembers!
result = app.invoke({"messages": [HumanMessage("What's my name?")]}, config=config)
print(result["messages"][-1].content)  # "Your name is Alice!"
```

### 3.2 How Thread Isolation Works

```python
# THREAD ISOLATION EXAMPLE:
# ─────────────────────────────────────────────────────────────────────────────

# Thread A: User Alice
config_a = {"configurable": {"thread_id": "alice-session-1"}}
app.invoke({"messages": [HumanMessage("I'm Alice")]}, config=config_a)

# Thread B: User Bob (COMPLETELY SEPARATE HISTORY)
config_b = {"configurable": {"thread_id": "bob-session-1"}}
app.invoke({"messages": [HumanMessage("I'm Bob")]}, config=config_b)

# Alice asks Bob's thread:
app.invoke({"messages": [HumanMessage("What's my name?")]}, config=config_b)
# Bot: "Your name is Bob!" (Alice's history NOT accessible)
```

### 3.3 Limitations of In-Memory Storage

| Limitation | Impact | Solution |
|------------|--------|----------|
| **Process restart = data lost** | All conversations disappear on restart | Use persistent checkpointer (SQLite/PostgreSQL) |
| **Single process only** | Can't scale to multiple workers | Use PostgreSQL checkpointer |
| **No disaster recovery** | Memory corruption = total loss | Database with backups |
| **Memory pressure** | Long conversations consume RAM | Windowed memory + summarization |

---

## 4. Implementation 2: Persistent Memory with PostgreSQL (Production)

### 4.1 Setting Up PostgreSQL with Docker

```bash
# ============================================
# POSTGRESQL SETUP (Production)
# ============================================

# 1. Start PostgreSQL container
docker run -d \
  --name langgraph-postgres \
  -e POSTGRES_USER=langgraph \
  -e POSTGRES_PASSWORD=langgraph \
  -e POSTGRES_DB=langgraph_memory \
  -p 5432:5432 \
  postgres:16

# 2. Verify connection
docker exec -it langgraph-postgres psql -U langgraph -d langgraph_memory
```

### 4.2 PostgreSQL Checkpointer Implementation

```python
# ============================================
# SHORT-TERM MEMORY: POSTGRESQL (Production)
# ============================================

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages

# 1. STATE
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

# 2. LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 3. NODE
def chatbot(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# 4. GRAPH
graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

# 5. POSTGRES CHECKPOINTER
# Connection string format: postgresql://user:pass@host:port/db
POSTGRES_CONN = "postgresql://langgraph:langgraph@localhost:5432/langgraph_memory"

checkpointer = PostgresSaver.from_conn_string(POSTGRES_CONN)

# Initialize tables (run ONCE)
# PostgresSaver.setup_tables(POSTGRES_CONN)

# 5. COMPILE
app = graph.compile(checkpointer=checkpointer)

# 6. RUN - PERSISTS ACROSS RESTARTS!
config = {"configurable": {"thread_id": "prod-user-123"}}

result = app.invoke({"messages": [HumanMessage("Hello, I'm Charlie")]}, config=config)
print(result["messages"][-1].content)

# RESTART APPLICATION - MEMORY PERSISTS!
result = app.invoke({"messages": [HumanMessage("What's my name?")]}, config=config)
print(result["messages"][-1].content)  # "Your name is Charlie!" ✅
```

### 4.3 Verifying Persistence

```python
# VERIFY PERSISTENCE IN DATABASE
# ─────────────────────────────────────────────────────────────────────────────

# Check tables created by PostgresSaver
docker exec -it langgraph-postgres psql -U langgraph -d langgraph_memory -c "\dt"

# Expected tables:
#  checkpoint_migrations
#  checkpoint_writes
#  checkpoints

# Inspect checkpoints
docker exec -it langgraph-postgres psql -U langgraph -d langgraph_memory -c "
SELECT thread_id, checkpoint_id, parent_checkpoint_id, 
       LEFT(checkpoint::text, 100) as checkpoint_preview
FROM checkpoints;
"

# Expected output:
#  thread_id      | checkpoint_id | parent_checkpoint_id | checkpoint_preview
#  prod-user-123  | uuid-1        |                      | {"messages": [...]}
#  prod-user-123  | uuid-2        | uuid-1               | {"messages": [...]}
```

---

## 5. Context Window Problem & Solutions

### 5.1 The Problem

```
CONTEXT WINDOW OVERFLOW:
─────────────────────────────────────────────────────────────────────────────
LLM Context Limits (approx):
├── GPT-4o:        128K tokens
├── GPT-4o-mini:   128K tokens
├── Claude 3.5:    200K tokens
└── Local models:  4K - 32K tokens

PROBLEM: Long conversations exceed context window
├── Error: "Context length exceeded"
├── Truncation: Old context silently dropped
├── Cost: More tokens = higher API costs
└── Latency: More tokens = slower generation
```

### 5.2 Solution 1: Trimming (Simple)

```python
# ============================================
# STRATEGY 1: TRIMMING (Keep Last N Messages)
# ============================================

from typing import Annotated
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage

def trim_messages_reducer(left: list, right: list, max_messages: int = 20):
    """Keep only the most recent messages"""
    combined = left + right
    if len(combined) > max_messages:
        # Always keep system message if present
        system_msgs = [m for m in combined if m.type == "system"]
        other_msgs = [m for m in combined if m.type != "system"]
        
        # Keep last N non-system messages
        trimmed = system_msgs + other_msgs[-(max_messages - len(system_msgs)):]
        return trimmed
    return combined

class TrimmedState(TypedDict):
    messages: Annotated[list, trim_messages_reducer]  # Custom reducer!

# Usage
graph = StateGraph(TrimmedState)
# ... rest same
```

### 5.3 Limitations of Trimming

| Limitation | Impact |
|------------|--------|
| **Loss of critical context** | Early instructions/preferences forgotten |
| **No intelligence** | Blindly drops oldest, may drop important info |
| **Hard threshold** | Sudden context loss at boundary |

---

## 6. Solution 2: Summarization (Intelligent)

### 6.1 Concept

> **Summarization** = Compress old conversation into a concise summary, preserving key facts while reducing tokens.

```
SUMMARIZATION FLOW:
─────────────────────────────────────────────────────────────────────────────
Before (200 messages, 50K tokens):
├── System prompt
├── Msg 1-150: Old conversation (detailed)
├── Msg 151-200: Recent conversation
└── Current query

After Summarization (50 messages, 8K tokens):
├── System prompt
├── Summary: "User Alice prefers concise answers, works in ML, discussed RAG vs fine-tuning..."
├── Msg 151-200: Recent conversation (full detail)
└── Current query

TOKEN REDUCTION: ~80% with minimal context loss!
```

### 6.2 Implementation: Summarization Workflow

```python
# ============================================
# STRATEGY 2: SUMMARIZATION WORKFLOW
# ============================================

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages
import operator

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 1. STATE WITH SUMMARY FIELD
class SummarizedState(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str  # Compressed history
    message_count: int

# 2. NODES

def chatbot(state: SummarizedState):
    """Generate response with context"""
    # Include summary if exists
    if state.get("summary"):
        context = [SystemMessage(content=f"Conversation summary: {state['summary']}")] + state["messages"]
    else:
        context = state["messages"]
    
    response = llm.invoke(context)
    return {"messages": [response], "message_count": state.get("message_count", 0) + 1}

def should_summarize(state: SummarizedState):
    """Trigger summarization every 10 messages"""
    return "summarize" if state.get("message_count", 0) % 10 == 0 and state["message_count"] > 10 else "continue"

async def summarize_history(state: SummarizedState):
    """Compress old messages into summary"""
    # Get all messages except last 5 (keep recent intact)
    recent = state["messages"][-5:]
    old = state["messages"][:-5]
    
    if not old:
        return {"summary": state.get("summary", "")}
    
    # Create summary prompt
    conversation_text = "\n".join([
        f"{m.type}: {m.content}" for m in old
    ])
    
    prompt = f"""Summarize this conversation concisely, preserving:
    - Key facts about the user
    - Important decisions made
    - Preferences mentioned
    - Outstanding tasks/questions
    
    Conversation:
    {conversation_text}"""
    
    summary = await llm.ainvoke(prompt)
    
    # Keep only recent messages + summary
    return {
        "messages": [SystemMessage(content=f"Previous conversation summary: {summary.content}")] + recent,
        "summary": summary.content,
        "message_count": 5  # Reset count (only recent messages remain)
    }

# 3. GRAPH WITH SUMMARIZATION LOOP
graph = StateGraph(SummarizedState)

graph.add_node("chatbot", chatbot)
graph.add_node("summarize", summarize_history)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", should_summarize, {
    "summarize": "summarize",
    "continue": END
})
graph.add_edge("summarize", "chatbot")  # Loop back after summarization

# 4. COMPILE
checkpointer = PostgresSaver.from_conn_string(POSTGRES_CONN)
app = graph.compile(checkpointer=checkpointer)

# 5. TEST
config = {"configurable": {"thread_id": "summary-user-1"}}
# ... conversation proceeds, auto-summarizes every 10 messages
```

### 6.3 Deletion in Summarization

```python
# DELETION STRATEGY: What gets removed during summarization
# ─────────────────────────────────────────────────────────────────────────────

def smart_summarize(state):
    """Smart deletion: Keep important, summarize rest"""
    messages = state["messages"]
    
    # Classify messages by importance
    system_msgs = [m for m in messages if m.type == "system"]
    tool_msgs = [m for m in messages if m.type == "tool"]
    human_ai_msgs = [m for m in messages if m.type in ("human", "ai")]
    
    # ALWAYS KEEP: System + Tool messages (critical for context)
    # SUMMARIZE: Human/AI messages older than threshold
    recent_human_ai = human_ai_msgs[-10:]  # Keep last 10
    old_human_ai = human_ai_msgs[:-10]
    
    if old_human_ai:
        summary = create_summary(old_human_ai)
        new_messages = system_msgs + tool_msgs + \
                       [SystemMessage(content=f"Summary: {summary}")] + \
                       recent_human_ai
    else:
        new_messages = messages
    
    return {"messages": new_messages}
```

---

## 7. Complete Production Implementation

### 7.1 All-in-One Short-Term Memory Chatbot

```python
# ============================================
# PRODUCTION SHORT-TERM MEMORY CHATBOT
# All features: PostgreSQL, Summarization, Thread Management
# ============================================

import os
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages
import operator

# ────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────────────────────────────────────────

POSTGRES_CONN = os.getenv("POSTGRES_CONN", "postgresql://langgraph:langgraph@localhost:5432/langgraph_memory")
SUMMARY_THRESHOLD = 10  # Summarize every N messages
MAX_RECENT_MESSAGES = 10  # Keep N recent messages after summarization

# ────────────────────────────────────────────────────────────────────────────
# STATE
# ────────────────────────────────────────────────────────────────────────────

class ProductionChatState(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str
    message_count: int
    thread_id: str  # For tracking

# ────────────────────────────────────────────────────────────────────────────
# LLM
# ────────────────────────────────────────────────────────────────────────────

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# ────────────────────────────────────────────────────────────────────────────
# NODES
# ────────────────────────────────────────────────────────────────────────────

def build_context(state: ProductionChatState):
    """Build LLM context with summary + recent messages"""
    context = []
    
    if state.get("summary"):
        context.append(SystemMessage(content=f"Conversation summary: {state['summary']}"))
    
    context.extend(state["messages"])
    return context

def chatbot(state: ProductionChatState):
    context = build_context(state)
    response = llm.invoke(context)
    return {
        "messages": [response],
        "message_count": state.get("message_count", 0) + 1
    }

def should_summarize(state: ProductionChatState):
    count = state.get("message_count", 0)
    return "summarize" if count > 0 and count % SUMMARY_THRESHOLD == 0 else "continue"

async def summarize_node(state: ProductionChatState):
    """Compress history, keep recent messages"""
    messages = state["messages"]
    summary = state.get("summary", "")
    
    if len(messages) <= MAX_RECENT_MESSAGES + 2:
        return {"summary": summary}  # Not enough to summarize
    
    # Split: recent (keep) vs old (summarize)
    recent = messages[-MAX_RECENT_MESSAGES:]
    old = messages[:-MAX_RECENT_MESSAGES]
    
    # Build conversation text
    conv_text = "\n".join([
        f"{m.type}: {m.content}" 
        for m in old
    ])
    
    prompt = f"""Create a concise summary preserving:
    - User identity, preferences, key facts
    - Decisions made, tasks agreed
    - Outstanding questions
    - Technical context
    
    Previous summary: {summary or 'None'}
    
    Old conversation:
    {conv_text}"""
    
    new_summary = await llm.ainvoke(prompt)
    
    # Rebuild messages: system + summary + recent
    new_messages = [
        SystemMessage(content=f"Conversation summary: {new_summary.content}")
    ] + recent
    
    return {
        "messages": new_messages,
        "summary": new_summary.content,
        "message_count": len(new_messages)  # Reset count
    }

# ────────────────────────────────────────────────────────────────────────────
# GRAPH
# ────────────────────────────────────────────────────────────────────────────

graph = StateGraph(ProductionChatState)

graph.add_node("chatbot", chatbot)
graph.add_node("summarize", summarize_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", should_summarize, {
    "summarize": "summarize",
    "continue": END
})
graph.add_edge("summarize", "chatbot")

# ────────────────────────────────────────────────────────────────────────────
# COMPILE WITH POSTGRES
# ────────────────────────────────────────────────────────────────────────────

checkpointer = PostgresSaver.from_conn_string(POSTGRES_CONN)
# PostgresSaver.setup_tables(POSTGRES_CONN)  # Run once

app = graph.compile(checkpointer=checkpointer)

# ────────────────────────────────────────────────────────────────────────────
# THREAD MANAGEMENT
# ────────────────────────────────────────────────────────────────────────────

def create_thread(user_id: str, session_id: str = None):
    """Generate unique thread_id"""
    import uuid
    if session_id:
        return f"{user_id}-{session_id}"
    return f"{user_id}-{uuid.uuid4().hex[:8]}"

def get_or_create_thread(user_id: str):
    """Get existing or create new thread for user"""
    # In real app: query DB for user's active thread
    return create_thread(user_id)

# ────────────────────────────────────────────────────────────────────────────
# USAGE EXAMPLE
# ────────────────────────────────────────────────────────────────────────────

async def chat(user_id: str, message: str):
    thread_id = get_or_create_thread(user_id)
    config = {"configurable": {"thread_id": thread_id}}
    
    result = await app.ainvoke({
        "messages": [HumanMessage(message)],
        "summary": "",
        "message_count": 0
    }, config=config)
    
    return result["messages"][-1].content

# Example usage:
# await chat("user-123", "Hi, I'm Alice!")
# await chat("user-123", "I prefer concise answers")
# await chat("user-123", "What's 2+2?")
# ... after 10 messages, auto-summarizes
```

---

## 8. Advanced: Multi-User Thread Management

```python
# ============================================
# THREAD MANAGEMENT SYSTEM
# ============================================

import uuid
from datetime import datetime
from typing import Optional

class ThreadManager:
    """Manage conversation threads for multiple users"""
    
    def __init__(self, store):
        self.store = store  # PostgresStore or InMemoryStore
    
    async def get_active_thread(self, user_id: str) -> str:
        """Get user's most recent active thread"""
        threads = await self.store.asearch(
            ("threads", user_id),
            query="",
            k=1,
            filter={"status": "active"}
        )
        if threads:
            return threads[0].key
        return await self.create_thread(user_id)
    
    async def create_thread(self, user_id: str, metadata: dict = None) -> str:
        """Create new conversation thread"""
        thread_id = f"{user_id}-{uuid.uuid4().hex[:8]}"
        
        await self.store.aput(
            ("threads", user_id),
            thread_id,
            {
                "created_at": datetime.now().isoformat(),
                "status": "active",
                "message_count": 0,
                **(metadata or {})
            }
        )
        return thread_id
    
    async def update_thread(self, thread_id: str, user_id: str, increment: int = 1):
        """Update thread metadata"""
        thread = await self.store.aget(("threads", thread_id), thread_id)
        if thread:
            thread.value["message_count"] += increment
            thread.value["last_activity"] = datetime.now().isoformat()
            await self.store.aput(("threads", thread_id), thread_id, thread.value)
    
    async def archive_thread(self, thread_id: str, user_id: str):
        """Archive (don't delete) old thread"""
        thread = await self.store.aget(("threads", thread_id), thread_id)
        if thread:
            thread.value["status"] = "archived"
            thread.value["archived_at"] = datetime.now().isoformat()
            await self.store.aput(("threads", thread_id), thread_id, thread.value)

# Usage in chatbot node:
async def chatbot_with_tracking(state, thread_manager):
    # ... existing logic ...
    await thread_manager.update_thread(
        state["thread_id"], 
        state["user_id"]
    )
    return {"messages": [response]}
```

---

## 9. Testing Short-Term Memory

```python
# ============================================
# TESTING SHORT-TERM MEMORY
# ============================================

import pytest
from langgraph.checkpoint.memory import MemorySaver

@pytest.fixture
def app():
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)

def test_short_term_memory_basic(app):
    """Test basic memory within a thread"""
    config = {"configurable": {"thread_id": "test-1"}}
    
    # Turn 1
    result = app.invoke({"messages": [HumanMessage("I'm Alice")]}, config=config)
    assert "Alice" in result["messages"][-1].content
    
    # Turn 2 - should remember
    result = app.invoke({"messages": [HumanMessage("What's my name?")]}, config=config)
    assert "Alice" in result["messages"][-1].content

def test_thread_isolation(app):
    """Test that threads are isolated"""
    config_a = {"configurable": {"thread_id": "user-a"}}
    config_b = {"configurable": {"thread_id": "user-b"}}
    
    app.invoke({"messages": [HumanMessage("I'm Alice")]}, config=config_a)
    app.invoke({"messages": [HumanMessage("I'm Bob")]}, config=config_b)
    
    # A should not know B's name
    result_a = app.invoke({"messages": [HumanMessage("Who am I?")]}, config=config_a)
    assert "Alice" in result_a["messages"][-1].content
    assert "Bob" not in result_a["messages"][-1].content
    
    # B should not know A's name
    result_b = app.invoke({"messages": [HumanMessage("Who am I?")]}, config=config_b)
    assert "Bob" in result_b["messages"][-1].content
    assert "Alice" not in result_b["messages"][-1].content

def test_summarization_trigger(app):
    """Test that summarization triggers at threshold"""
    config = {"configurable": {"thread_id": "summary-test"}}
    
    # Send 12 messages (threshold = 10)
    for i in range(12):
        app.invoke({"messages": [HumanMessage(f"Message {i}")]}, config=config)
    
    # Check that summary was created
    final_state = app.get_state(config)
    assert final_state.values.get("summary") != ""
    assert final_state.values["message_count"] < 12  # Reset after summarization

def test_persistence_across_restarts():
    """Test PostgreSQL persistence"""
    # This requires actual PostgreSQL
    # 1. Run with PostgresSaver, send messages
    # 2. Restart application (new process)
    # 3. Continue conversation with same thread_id
    # 4. Verify history remembered
    pass  # Integration test
```

---

## 10. Common Pitfalls & Solutions

| Pitfall | Cause | Solution |
|---------|-------|----------|
| **Memory not working** | Missing `checkpointer` in compile | Add `checkpointer=MemorySaver()` or persistent |
| **Threads not isolated** | Same `thread_id` used | Generate unique `thread_id` per user/session |
| **Context overflow** | No summarization/trimming | Implement summarization at threshold |
| **Lost context after restart** | Using `MemorySaver` in prod | Use `PostgresSaver` or `SqliteSaver` |
| **Slow responses** | Huge context window | Implement summarization + trimming |
| **Summary loses key info** | Blind summarization | Smart summarization: keep system/tool messages |
| **Thread ID collision** | Predictable IDs | Use UUID: `f"user-{uuid.uuid4().hex[:8]}"` |

---

## 11. Quick Reference: Short-Term Memory Cheat Sheet

```python
# ============================================
# SHORT-TERM MEMORY QUICK REFERENCE
# ============================================

# 1. BASIC SETUP (Development)
from langgraph.checkpoint.memory import MemorySaver
checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

# 2. PRODUCTION SETUP (PostgreSQL)
from langgraph.checkpoint.postgres import PostgresSaver
checkpointer = PostgresSaver.from_conn_string("postgresql://...")
app = graph.compile(checkpointer=checkpointer)

# 3. THREAD ID (Required!)
config = {"configurable": {"thread_id": "unique-thread-id"}}

# 4. INVOKE WITH MEMORY
result = app.invoke({"messages": [HumanMessage("Hi")]}, config=config)

# 5. STATE DEFINITION
class State(TypedDict):
    messages: Annotated[list, add_messages]

# 6. SUMMARIZATION THRESHOLD
SUMMARY_THRESHOLD = 10
def should_summarize(state):
    return "summarize" if state["message_count"] % SUMMARY_THRESHOLD == 0 else "continue"

# 7. TRIMMING REDUCER
def trim_reducer(left, right, max=20):
    return (left + right)[-max:]

# 8. CUSTOM SUMMARY NODE
async def summarize(state):
    old = state["messages"][:-10]
    recent = state["messages"][-10:]
    summary = await llm.ainvoke(f"Summarize: {old}")
    return {
        "messages": [SystemMessage(f"Summary: {summary}")] + recent,
        "summary": summary.content
    }

# 9. STREAMING WITH MEMORY
async for chunk in app.astream(input, config, stream_mode="messages"):
    print(chunk.content, end="")

# 10. GET STATE HISTORY (Time Travel)
history = list(app.get_state_history(config))
```

---

## 12. Key Takeaways

| Concept | Essence |
|---------|---------|
| **Stateless LLMs** | Every call independent — `y = f(x; θ)` — no built-in memory |
| **Short-term Memory** | Conversation history within a session/thread |
| **Core Components** | State (`MessagesState`) + Checkpointer + Thread ID |
| **Development** | `MemorySaver` — in-memory, lost on restart |
| **Production** | `PostgresSaver` — persistent, scalable, survives restarts |
| **Thread ID** | Isolates conversations — one per user/session |
| **Context Window** | Limited tokens — requires management (trimming/summarization) |
| **Trimming** | Simple: keep last N messages — may lose important context |
| **Summarization** | Intelligent: compress old history, keep key facts |
| **Best Practice** | PostgreSQL + Summarization + Thread management |

---

## 13. Resources & References

### Videos
- **CampusX:** https://youtu.be/FSBkTI1QuvY

### Official Documentation
- **Checkpointers:** https://docs.langchain.com/oss/python/langgraph/checkpointers
- **PostgreSQL Checkpointer:** https://docs.langchain.com/oss/python/langgraph/checkpointers#postgresql
- **Memory Management:** https://docs.langchain.com/oss/python/langgraph/memory
- **Persistence:** https://docs.langchain.com/oss/python/langgraph/persistence
