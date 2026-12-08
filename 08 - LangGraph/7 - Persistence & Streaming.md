# LangGraph Lecture 7: Persistence & Streaming

## 1. Overview: The Production-Ready Pillars

```
┌────────────────────────────────────────────────────────────────────────────┐
│                    PERSISTENCE & STREAMING: TWO PILLARS                    │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│  PERSISTENCE (State over Time)           STREAMING (State in Real-Time)    │
│  ─────────────────────────────           ──────────────────────────        │
│                                                                            │
│  • Save & restore workflow state         • Token-by-token output           │
│  • Every intermediate state stored       • Typewriter effect UX            │
│  • Enable: Resume, Fault Tolerance       • Immediate feedback              │
│  • Enable: Time Travel, Debugging        • Long output handling            │
│  • Enable: Short-term Memory             • Cost savings (early stop)       │
│  • Enable: Human-in-the-Loop             • Multi-modal support             │
│                                                                            │
│  BACKEND: Checkpointer                    BACKEND: Async generators        │
│  (Memory, SQLite, PostgreSQL)             (astream, write_stream)          │
│                                                                            │
│  TOGETHER: Production-ready agents that remember, resume, and respond      │
│  in real-time!                                                             │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## PART A: PERSISTENCE & TIME TRAVEL

---

## 2. Persistence Fundamentals

### 2.1 The Problem: Ephemeral State

```
LANGGRAPH DEFAULT BEHAVIOR (Without Persistence):
─────────────────────────────────────────────────────────────────────────────
START
  │
  ▼
Node 1: state.name = "A" → "B"
  │
  ▼
Node 2: state.name = "B" → "C"
  │
  ▼
END → Final state: {name: "C"}
  │
  ▼
💀 STATE ERASED FROM MEMORY 💀
  │
  ▼
Next invoke: COMPLETELY FRESH START
  • No memory of previous execution
  • No access to intermediate values
  • Crash = total loss of progress
  • Chatbot = amnesia every conversation
```

### 2.2 The Solution: Persistence

> **Persistence in LangGraph** refers to the ability to save and restore the state of a workflow over time — including **every intermediate state**, not just the final value.

```
PERSISTENCE ENABLES:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│  1. SHORT-TERM MEMORY                                                   │
│     • Chat history preserved across invocations                         │
│     • Thread-based conversations (thread_id)                            │
│                                                                         │
│  2. FAULT TOLERANCE                                                     │
│     • Resume from crash point (not from start)                          │
│     • Server crash, API failure, timeout → recover                      │
│                                                                         │
│  3. HUMAN-IN-THE-LOOP (HITL)                                            │
│     • Pause at interrupt, resume after human decision                   │
│     • State preserved during wait                                       │
│                                                                         │
│  4. TIME TRAVEL / DEBUGGING                                             │
│     • Inspect state at ANY past checkpoint                              │
│     • Branch from any historical state                                  │
│     • "What if" analysis                                                │
└─────────────────────────────────────────────────────────────────────────┘
```

### 2.3 What Gets Stored: Complete History

```
STATE HISTORY WITH PERSISTENCE:
─────────────────────────────────────────────────────────────────────────────
WorkFlow: Node1(name: A→B) → Node2(name: B→C)

WITHOUT Persistence:  Final = {name: "C"}
WITH Persistence:     History = [
    Checkpoint 1: {name: "A"}  (after START)
    Checkpoint 2: {name: "B"}  (after Node1)
    Checkpoint 3: {name: "C"}  (after Node2 = FINAL)
]

EACH CHECKPOINT CONTAINS:
├── Full state snapshot
├── Metadata (timestamp, node, thread_id)
├── Parent checkpoint reference
└── Checkpoint ID (unique identifier)
```

---

## 3. Checkpointers: The Persistence Backend

### 3.1 Checkpointer Types

| Checkpointer | Use Case | Pros | Cons |
|--------------|----------|------|------|
| **MemorySaver** | Development, testing | Fast, zero config | Lost on process restart |
| **SqliteSaver** | Local dev, small prod | Persistent, file-based, SQL queries | Single writer, limited scale |
| **PostgresSaver** | Production | Scalable, concurrent, ACID | Requires PostgreSQL server |
| **Custom** | Special needs | Full control | More implementation work |

### 3.2 Installation & Setup

```bash
# Core
pip install -U langgraph

# Checkpointers
pip install -U langgraph-checkpoint-sqlite    # SQLite
pip install -U langgraph-checkpoint-postgres  # PostgreSQL
```

```python
# IMPORTS
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.postgres import PostgresSaver

# 1. MEMORY (Development)
checkpointer = MemorySaver()

# 2. SQLITE (Local persistent)
checkpointer = SqliteSaver.from_conn_string("sqlite:///checkpoints.db")

# 3. POSTGRESQL (Production)
checkpointer = PostgresSaver.from_conn_string(
    "postgresql://user:pass@localhost:5432/langgraph"
)
# Initialize tables (run once)
PostgresSaver.setup_tables(conn_string)
```

---

## 4. Threads: The Conversation Isolation Unit

### 4.1 Thread Concept

```
THREADS = Isolated Conversation Contexts
─────────────────────────────────────────────────────────────────────────────
Each thread_id = One independent conversation/history

Thread "user-123":  [Msg1, Msg2, Msg3, ...]  → Checkpoint history
Thread "user-456":  [Msg1, Msg2, ...]        → Separate history
Thread "session-789": [Msg1, ...]            → Separate history

THREAD_ID PASSED IN CONFIG:
─────────────────────────────────────────────────────────────────────────────
config = {
    "configurable": {
        "thread_id": "user-123"  # REQUIRED for persistence
    }
}

result = app.invoke(input, config=config)
# State saved under thread_id "user-123"
```

### 4.3 Thread Management

```python
# CREATE NEW CONVERSATION
config = {"configurable": {"thread_id": "new-conversation-1"}}
result = app.invoke({"messages": [HumanMessage("Hello")]}, config=config)

# CONTINUE EXISTING CONVERSATION
config = {"configurable": {"thread_id": "existing-thread-123"}}
result = app.invoke({"messages": [HumanMessage("How are you?")]}, config=config)
# Remembers previous messages!

# LIST ALL THREADS (SQLite/Postgres)
# checkpointer.list(config=None) → Returns all thread_ids

# DELETE THREAD (cleanup)
# checkpointer.delete_thread(thread_id="old-thread")
```

---

## 5. Complete Persistence Implementation

### 5.1 Basic Chatbot with Persistence

```python
# ============================================
# CHATBOT WITH PERSISTENCE
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages

# 1. STATE
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

# 2. NODE
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

def chatbot(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# 3. GRAPH
graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

# 4. COMPILE WITH CHECKPOINTER
checkpointer = SqliteSaver.from_conn_string("sqlite:///chatbot.db")
app = graph.compile(checkpointer=checkpointer)

# 5. RUN WITH THREAD_ID
config = {"configurable": {"thread_id": "user-123"}}

# First message
result = app.invoke(
    {"messages": [HumanMessage("Hi, I'm Alice")]}, 
    config=config
)
print(result["messages"][-1].content)

# Second message (REMEMBERS Alice!)
result = app.invoke(
    {"messages": [HumanMessage("What's my name?")]}, 
    config=config
)
print(result["messages"][-1].content)  # "Your name is Alice!"
```

### 5.2 Streaming with Persistence

```python
# STREAMING + PERSISTENCE COMBINED
async for chunk in app.astream(
    {"messages": [HumanMessage("Tell me a story")]},
    config=config,
    stream_mode="messages"
):
    print(chunk[0].content, end="", flush=True)

# State automatically checkpointed after each superstep
```

---

## 6. Fault Tolerance: Resume from Failure

### 6.1 Crash Recovery

```
FAULT TOLERANCE SCENARIO:
─────────────────────────────────────────────────────────────────────────────
Workflow: A → B → C → D (long-running, 30 min)

Timeline:
00:00  START
00:05  Node A complete ✓ (checkpoint saved)
00:15  Node B complete ✓ (checkpoint saved)
00:25  Node C RUNNING... 💥 CRASH! (API timeout)
00:26  Server restarts
00:27  Resume from Node C checkpoint
00:27  Node C retries ✓
00:35  Node D complete ✓
00:35  END

WITHOUT PERSISTENCE: Restart from A (lose 25 min)
WITH PERSISTENCE:    Resume from C (lose ~1 min)
```

### 6.2 Implementation: Automatic Retry + Resume

```python
from langgraph.graph import RetryPolicy

# Node with retry policy
graph.add_node(
    "unreliable_api",
    api_call_node,
    retry=RetryPolicy(
        max_attempts=3,
        backoff_factor=2.0,      # 1s, 2s, 4s
        retry_on=(ConnectionError, TimeoutError, RateLimitError)
    )
)

# If all retries fail → state preserved at that node
# Manual resume:
config = {"configurable": {"thread_id": "task-123"}}
# Fix the issue, then:
result = app.invoke(None, config=config)  # None = resume from checkpoint
```

---

## 7. Human-in-the-Loop (HITL) with Persistence

### 7.1 Interrupt & Resume Pattern

```python
# ============================================
# HUMAN-IN-THE-LOOP WITH PERSISTENCE
# ============================================

from langgraph.types import interrupt, Command

def human_approval(state):
    """Pause for human decision"""
    decision = interrupt({
        "type": "approval_request",
        "action": state["proposed_action"],
        "risk": state["risk_level"],
        "details": state["details"]
    })
    return {"human_decision": decision}

def execute_action(state):
    if state["human_decision"]["approved"]:
        result = execute(state["proposed_action"])
        return {"result": result}
    return {"result": "Cancelled by human"}

# GRAPH
graph = StateGraph(State)
graph.add_node("propose", propose_action)
graph.add_node("human_approval", human_approval)
graph.add_node("execute", execute_action)

graph.add_edge(START, "propose")
graph.add_edge("propose", "human_approval")
graph.add_conditional_edges("human_approval",
    lambda s: "execute" if s["human_decision"]["approved"] else END
)
graph.add_edge("execute", END)

# COMPILE WITH CHECKPOINTER (REQUIRED for HITL)
app = graph.compile(checkpointer=MemorySaver())

# RUN → PAUSES at interrupt
config = {"configurable": {"thread_id": "approval-1"}}
result = app.invoke({"proposed_action": "delete_database"})

# State shows: {"__interrupt__": [...]}

# HUMAN REVIEWS... then RESUMES:
decision = {"approved": True, "notes": "Verified backup exists"}
result = app.invoke(Command(resume=decision), config=config)
# Continues from interrupt point!
```

### 7.2 Real-World: Approval Workflow

```python
# EXPENSE APPROVAL EXAMPLE
class ExpenseState(TypedDict):
    amount: float
    description: str
    receipts: list
    approved: bool
    approver_notes: str

def submit_expense(state):
    return {"status": "pending"}

def manager_review(state):
    decision = interrupt({
        "type": "expense_approval",
        "amount": state["amount"],
        "description": state["description"],
        "receipts": state["receipts"]
    })
    return {"approved": decision["approved"], "approver_notes": decision["notes"]}

def process_payment(state):
    if state["approved"]:
        return {"status": "paid", "transaction_id": process(state["amount"])}
    return {"status": "rejected"}

# Compile with persistence
app = graph.compile(checkpointer=SqliteSaver("sqlite:///expenses.db"))

# Submit
app.invoke({"amount": 5000, "description": "Conference", "receipts": [...]}, 
           config={"thread_id": "expense-001"})

# Manager reviews in separate session (same thread_id)
app.invoke(Command(resume={"approved": True, "notes": "Approved per policy"}), 
           config={"thread_id": "expense-001"})
```

---

## 8. Time Travel: Debugging & Branching

### 8.1 State History API

```python
# ============================================
# TIME TRAVEL: INSPECT & BRANCH FROM HISTORY
# ============================================

# GET FULL HISTORY
history = list(app.get_state_history(config))
# Returns list of StateSnapshot objects (latest first)

for i, snapshot in enumerate(history):
    print(f"Checkpoint {i}:")
    print(f"  ID: {snapshot.config['configurable']['checkpoint_id']}")
    print(f"  State: {snapshot.values}")
    print(f"  Next nodes: {snapshot.next}")
    print(f"  Parent: {snapshot.parent_config}")

# SNAPSHOT STRUCTURE:
# {
#     "values": {...},           # Full state at that point
#     "next": ["node_name"],     # Next nodes to execute
#     "config": {...},           # Config with checkpoint_id
#     "parent_config": {...},    # Previous checkpoint config
#     "metadata": {...}          # Timestamp, step, etc.
# }
```

### 8.2 Branching from History

```
TIME TRAVEL BRANCHING:
─────────────────────────────────────────────────────────────────────────────
Original Execution:     Joke about "Pizza" → Explanation about "Pizza"
                        │
                        ▼ (Time travel to checkpoint after joke)
Branch 1:               Joke about "Pizza" → Explanation about "Pizza"
Branch 2:               Joke about "Samosa" → Explanation about "Samosa"  ← STATE UPDATED
Branch 3:               Joke about "Taco" → Explanation about "Taco"      ← STATE UPDATED
```

```python
# BRANCH FROM HISTORICAL CHECKPOINT
history = list(app.get_state_history(config))

# Go back to checkpoint 2 (after joke generation)
target_checkpoint = history[2].config  # Config with specific checkpoint_id

# UPDATE STATE at that checkpoint
new_state = app.get_state(target_checkpoint)
new_state.values["topic"] = "Samosa"  # Change Pizza → Samosa
app.update_state(target_checkpoint, {"topic": "Samosa"})

# RESUME FROM UPDATED CHECKPOINT (creates NEW branch)
result = app.invoke(None, config=target_checkpoint)
# Generates Samosa joke + Samosa explanation!
```

### 8.3 Practical Debugging with Time Travel

```python
# DEBUGGING WORKFLOW
def debug_workflow(app, config):
    """Inspect full execution history"""
    history = list(app.get_state_history(config))
    
    print("=== EXECUTION HISTORY ===")
    for i, snap in enumerate(history):
        print(f"\nStep {i}:")
        print(f"  Checkpoint: {snap.config['configurable'].get('checkpoint_id', 'N/A')[:8]}...")
        print(f"  Next nodes: {snap.next}")
        print(f"  State keys: {list(snap.values.keys())}")
        if snap.values.get("messages"):
            last_msg = snap.values["messages"][-1]
            print(f"  Last message: {type(last_msg).__name__}: {str(last_msg.content)[:50]}...")
    
    # Find where error occurred
    error_steps = [i for i, s in enumerate(history) if "error" in str(s.values)]
    if error_steps:
        print(f"\n❌ Errors at steps: {error_steps}")

# RESUME FROM BEFORE ERROR
if error_steps:
    before_error = history[error_steps[0] + 1].config
    # Fix input, resume
    fixed_input = {"corrected": "data"}
    result = app.invoke(fixed_input, config=before_error)
```

---

## 9. Short-Term Memory: Chat History Management

### 9.1 MessagesState & add_messages

```python
# ============================================
# SHORT-TERM MEMORY: MESSAGE HISTORY
# ============================================

from langgraph.graph import MessagesState
# MessagesState = TypedDict with:
# messages: Annotated[list, add_messages]

# add_messages REDUCER:
# - Appends new messages to existing list
# - Handles message IDs correctly
# - Preserves message order

class ChatState(MessagesState):
    # Extends MessagesState, adds custom fields
    user_name: str
    session_data: dict

# USAGE:
graph = StateGraph(ChatState)
# Messages automatically accumulate across invocations
# (with same thread_id)
```

### 9.2 Memory Management Strategies

```python
# STRATEGY 1: Windowed Memory (keep last N messages)
def windowed_memory(state: ChatState, window=20):
    if len(state["messages"]) > window:
        # Keep system message + last N messages
        system_msgs = [m for m in state["messages"] if m.type == "system"]
        recent = state["messages"][-window:]
        return {"messages": system_msgs + recent}
    return {}

# STRATEGY 2: Summarization (compress old messages)
async def summarize_old_messages(state: ChatState, keep_recent=10):
    if len(state["messages"]) > keep_recent + 2:  # +2 for system + current
        old = state["messages"][:-keep_recent]
        recent = state["messages"][-keep_recent:]
        
        summary = await llm.ainvoke(f"Summarize: {old}")
        system_msg = SystemMessage(content=f"Previous conversation: {summary}")
        
        return {"messages": [system_msg] + recent}
    return {}

# STRATEGY 3: Hybrid (window + summary)
# Used in production chatbots (see Context Engineering lecture)
```

---

## PART B: STREAMING

---

## 10. Streaming Fundamentals

### 10.1 What is Streaming?

> **Streaming** in LLMs means the model starts sending tokens as soon as they are generated, instead of waiting for the entire response to be ready.

```
WITHOUT STREAMING:          WITH STREAMING:
─────────────────          ───────────────
LLM thinks...              LLM generates...
LLM generates...           Token 1 → User sees "H"
LLM finishes...            Token 2 → User sees "He"
LLM returns ALL            Token 3 → User sees "Hel"
User sees full response    Token 4 → User sees "Hell"
(at once, after delay)     Token 5 → User sees "Hello"
                           (typewriter effect)
```

### 10.2 Why Streaming Matters

| Benefit | Explanation |
|---------|-------------|
| **Faster Perceived Latency** | User sees first token in ~500ms vs 5-10s for full response |
| **Prevents Drop-off** | Non-tech users think app froze without streaming |
| **Human-like UX** | Mimics natural conversation, builds trust |
| **Multi-modal Ready** | Essential for voice (Alexa), code, long-form |
| **Early Termination** | User can stop generation mid-stream → save tokens/cost |
| **Progress Visibility** | Show agent steps: "Searching..." → "Analyzing..." → "Writing..." |

---

## 11. LangGraph Streaming Modes

### 11.1 Stream Modes

```python
# STREAM_MODE OPTIONS:
# ─────────────────────────────────────────────────────────────────────────────
# "values"     → Full state after EACH superstep (node completion)
# "updates"    → Node-level updates (what each node returned)
# "messages"   → LLM token chunks (for typewriter effect)
# "custom"     → Custom streaming (debug, metrics)
# ─────────────────────────────────────────────────────────────────────────────

# 1. VALUES: State progression
async for state in app.astream(input, config, stream_mode="values"):
    print(f"State keys: {list(state.keys())}")
    # Shows accumulated state after each node

# 2. UPDATES: Node events
async for update in app.astream(input, config, stream_mode="updates"):
    for node, output in update.items():
        print(f"Node '{node}' finished: {list(output.keys())}")
    # Shows which node completed and what it returned

# 3. MESSAGES: Token streaming (TYPEWRITER)
async for msg_chunk, metadata in app.astream(
    input, config, stream_mode="messages"
):
    print(msg_chunk.content, end="", flush=True)
    # msg_chunk = AIMessageChunk with .content
    # metadata = {"langgraph_node": "chatbot", ...}
```

### 11.2 Streaming Implementation

```python
# ============================================
# STREAMLIT CHATBOT WITH STREAMING
# ============================================

import streamlit as st
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages

# 1. STATE
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

# 2. LLM WITH STREAMING
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, streaming=True)

def chatbot(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# 3. GRAPH
graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

# 4. COMPILE
checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

# 5. STREAMLIT UI
st.title("🤖 Streaming Chatbot")

# Initialize session
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit-chat-1"

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
if user_input := st.chat_input("Ask me anything..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)
    
    # STREAM RESPONSE
    with st.chat_message("assistant"):
        # Create placeholder for streaming
        message_placeholder = st.empty()
        full_response = ""
        
        # STREAM FROM LANGGRAPH
        async for msg_chunk, metadata in app.astream(
            {"messages": [HumanMessage(user_input)]},
            config=config,
            stream_mode="messages"
        ):
            chunk_content = msg_chunk.content
            full_response += chunk_content
            message_placeholder.write(full_response + "▌")  # Cursor effect
        
        message_placeholder.write(full_response)  # Final without cursor
    
    # Store in session
    st.session_state.messages.append({"role": "assistant", "content": full_response})
```

### 11.3 Backend Streaming (FastAPI Example)

```python
# ============================================
# FASTAPI STREAMING ENDPOINT
# ============================================

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import asyncio

app = FastAPI()

class ChatRequest(BaseModel):
    message: str
    thread_id: str

async def stream_generator(message: str, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    
    async for msg_chunk, metadata in app.astream(
        {"messages": [HumanMessage(message)]},
        config=config,
        stream_mode="messages"
    ):
        yield f"data: {msg_chunk.content}\n\n"
    
    yield "data: [DONE]\n\n"

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    return StreamingResponse(
        stream_generator(request.message, request.thread_id),
        media_type="text/event-stream"
    )

# Frontend consumes via EventSource:
# const evtSource = new EventSource('/chat/stream');
# evtSource.onmessage = (e) => { if(e.data !== '[DONE]') appendToken(e.data); }
```

---

## 12. Advanced Streaming Patterns

### 12.1 Multi-Modal Streaming (Agent Steps)

```python
# ============================================
# STREAMING AGENT PROGRESS (Not Just LLM Tokens)
# ============================================

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    current_step: str
    tool_calls: list

async def agent_node(state):
    # This node can YIELD progress updates
    yield {"current_step": "searching", "tool_calls": [{"tool": "web_search", "query": "AI news"}]}
    await asyncio.sleep(1)
    
    results = await search_tool("AI news")
    yield {"current_step": "analyzing", "tool_calls": []}
    await asyncio.sleep(1)
    
    analysis = await analyze(results)
    yield {"current_step": "writing", "tool_calls": []}
    await asyncio.sleep(1)
    
    return {"messages": [AIMessage(analysis)]}

# STREAMING WITH CUSTOM MODE
async for update in app.astream(input, config, stream_mode="custom"):
    if "current_step" in update:
        print(f"🔄 {update['current_step']}...")
    if "messages" in update:
        for msg in update["messages"]:
            print(msg.content, end="")
```

### 12.2 Streaming with Tool Calls Visibility

```python
# Show tool calls as they happen
async for msg_chunk, metadata in app.astream(
    input, config, stream_mode="messages"
):
    # Check if chunk is tool call
    if hasattr(msg_chunk, 'tool_calls') and msg_chunk.tool_calls:
        for tc in msg_chunk.tool_calls:
            print(f"🔧 Calling {tc['name']}({tc['args']})")
    else:
        print(msg_chunk.content, end="", flush=True)
```

### 12.3 Cancelable Streaming (Save Tokens/Cost)

```python
# ============================================
# EARLY TERMINATION: User Can Stop Generation
# ============================================

class CancelableState(TypedDict):
    messages: Annotated[list, add_messages]
    cancelled: bool

async def stream_with_cancel(state, abort_signal):
    """Generator that respects abort signal"""
    config = {"configurable": {"thread_id": state["thread_id"]}}
    
    async for msg_chunk, metadata in app.astream(
        state, config, stream_mode="messages"
    ):
        if abort_signal.is_set():
            # Save partial response
            partial = state.get("partial_response", "") + msg_chunk.content
            return {"cancelled": True, "partial_response": partial}
        
        yield msg_chunk.content

# Frontend: AbortController
# const controller = new AbortController();
# fetch('/stream', {signal: controller.signal});
# button.onclick = () => controller.abort();
```

---

## 13. Combining Persistence + Streaming (Production Pattern)

### 13.1 Complete Production Chatbot

```python
# ============================================
# PRODUCTION CHATBOT: PERSISTENCE + STREAMING + HITL
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import interrupt, Command
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages

# STATE
class ProductionChatState(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
    session_id: str
    requires_approval: bool
    approval_reason: str

# NODES
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, streaming=True)

SYSTEM_PROMPT = """You are a helpful assistant. For sensitive actions (payments, deletions, admin), 
request human approval by responding with: [APPROVAL_NEEDED: reason]"""

def chatbot(state):
    messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    
    # Check for approval trigger
    if "[APPROVAL_NEEDED:" in response.content:
        reason = response.content.split("[APPROVAL_NEEDED:")[1].split("]")[0]
        return {
            "messages": [response],
            "requires_approval": True,
            "approval_reason": reason
        }
    return {"messages": [response], "requires_approval": False}

def human_approval(state):
    decision = interrupt({
        "type": "approval_required",
        "reason": state["approval_reason"],
        "last_message": state["messages"][-1].content
    })
    return {"human_decision": decision}

def execute_approved(state):
    if state["human_decision"].get("approved"):
        return {"messages": [AIMessage("Action executed successfully.")]}
    return {"messages": [AIMessage("Action cancelled.")]}

# GRAPH
graph = StateGraph(ProductionChatState)
graph.add_node("chatbot", chatbot)
graph.add_node("human_approval", human_approval)
graph.add_node("execute", execute_approved)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", 
    lambda s: "human_approval" if s["requires_approval"] else END
)
graph.add_edge("human_approval", "execute")
graph.add_edge("execute", END)

# COMPILE WITH PRODUCTION CHECKPOINTER
checkpointer = PostgresSaver.from_conn_string(
    "postgresql://user:pass@localhost/production_chat"
)
app = graph.compile(checkpointer=checkpointer)

# USAGE
config = {"configurable": {
    "thread_id": "user-123-session-456",
    "user_id": "user-123"
}}

# Stream with persistence
async for chunk in app.astream(
    {"messages": [HumanMessage("Delete my account")]},
    config=config,
    stream_mode="messages"
):
    print(chunk[0].content, end="")

# If approval needed → pauses → resume with Command(resume={...})
```

---

## 14. Performance & Best Practices

### 14.1 Persistence Performance

| Checkpointer | Write Latency | Read Latency | Scale |
|--------------|---------------|--------------|-------|
| MemorySaver  | <1ms          | <1ms         | Single process |
| SqliteSaver  | 5-20ms        | 5-15ms       | ~100 concurrent |
| PostgresSaver| 10-50ms       | 10-30ms      | 1000+ concurrent |

### 14.2 Optimization Tips

```python
# 1. CHECKPOINT ONLY WHEN NEEDED
# Disable for pure compute nodes
graph.add_node("compute", compute_node)  # No external calls
# LangGraph checkpoints after EVERY superstep by default
# For high-frequency nodes, consider custom checkpointer

# 2. BATCH CHECKPOINTS (Custom)
class BatchedCheckpointer:
    def __init__(self, base_checkpointer, batch_size=5):
        self.base = base_checkpointer
        self.batch_size = batch_size
        self.pending = []
    
    def put(self, config, checkpoint, metadata):
        self.pending.append((config, checkpoint, metadata))
        if len(self.pending) >= self.batch_size:
            self.flush()
    
    def flush(self):
        for config, cp, meta in self.pending:
            self.base.put(config, cp, meta)
        self.pending = []

# 3. STREAMING OPTIMIZATION
llm = ChatOpenAI(
    model="gpt-4o-mini",
    streaming=True,
    # Reduce buffer for faster first token
    model_kwargs={"stream_options": {"include_usage": True}}
)
```

### 14.3 Monitoring & Observability

```python
# LANGSMITH INTEGRATION (Auto with env vars)
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-key"
os.environ["LANGCHAIN_PROJECT"] = "production-chatbot"

# Traces show:
# - Checkpoint saves/restores
# - Stream chunks timing
# - HITL interrupt/resume
# - Time travel branches
# - Token usage per node

# CUSTOM METRICS
from langsmith import traceable

@traceable(name="chat_stream")
async def stream_chat(message, thread_id):
    # Automatically traced
    async for chunk in app.astream(...):
        yield chunk
```

---

## 15. Common Pitfalls & Solutions

### 15.1 Persistence Pitfalls

| Pitfall | Solution |
|---------|----------|
| **Forgot thread_id** | Always pass `config={"configurable": {"thread_id": "..."}}` |
| **State not serializable** | Use JSON-serializable types only; avoid custom objects |
| **Checkpoint bloat** | Implement windowed memory or summarization |
| **Concurrent writes conflict** | Use PostgresSaver for concurrent access; SQLite is single-writer |
| **Memory leak in MemorySaver** | Don't use MemorySaver in long-running production; use SQLite/Postgres |

### 15.2 Streaming Pitfalls

| Pitfall | Solution |
|---------|----------|
| **No streaming with invoke()** | Use `astream()` not `ainvoke()` for streaming |
| **LLM not streaming** | Set `streaming=True` on ChatOpenAI |
| **UI freezing** | Use async generators + proper frontend handling (SSE, WebSocket) |
| **Token buffering** | Some providers buffer; check provider settings |
| **Cancellation not working** | Implement AbortController on frontend + check signal in generator |

---

## 16. Quick Reference: Persistence & Streaming Cheat Sheet

```python
# ============================================
# PERSISTENCE QUICK REFERENCE
# ============================================

# CHECKPOINTERS
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.postgres import PostgresSaver

checkpointer = MemorySaver()                                    # Dev
checkpointer = SqliteSaver.from_conn_string("sqlite:///db")     # Local
checkpointer = PostgresSaver.from_conn_string("postgresql://")  # Prod

# COMPILE
app = graph.compile(checkpointer=checkpointer)

# INVOKE WITH THREAD
config = {"configurable": {"thread_id": "unique-thread-id"}}
result = app.invoke(input, config=config)

# RESUME (same thread_id)
result = app.invoke(new_input, config=config)

# TIME TRAVEL
history = list(app.get_state_history(config))
past_config = history[3].config
app.update_state(past_config, {"key": "new_value"})  # Branch
app.invoke(None, config=past_config)                 # Resume branch

# HITL
from langgraph.types import interrupt, Command

def hitl_node(state):
    decision = interrupt({"question": "Approve?"})
    return {"decision": decision}

# Resume: app.invoke(Command(resume={"approved": True}), config)

# ============================================
# STREAMING QUICK REFERENCE
# ============================================

# LLM STREAMING
llm = ChatOpenAI(model="gpt-4o-mini", streaming=True)

# STREAM MODES
async for state in app.astream(input, config, stream_mode="values"):
    # Full state after each superstep
    
async for update in app.astream(input, config, stream_mode="updates"):
    # Node-level events
    
async for msg_chunk, metadata in app.astream(
    input, config, stream_mode="messages"
):
    # Token chunks (typewriter)
    print(msg_chunk.content, end="", flush=True)

# STREAMLIT INTEGRATION
with st.chat_message("assistant"):
    placeholder = st.empty()
    full = ""
    async for chunk, _ in app.astream(..., stream_mode="messages"):
        full += chunk.content
        placeholder.write(full + "▌")
    placeholder.write(full)

# FASTAPI SSE
async def stream_gen():
    async for chunk, _ in app.astream(..., stream_mode="messages"):
        yield f"data: {chunk.content}\n\n"
    yield "data: [DONE]\n\n"

return StreamingResponse(stream_gen(), media_type="text/event-stream")

# CANCELLATION
abort_signal = asyncio.Event()
async for chunk in app.astream(..., stream_mode="messages"):
    if abort_signal.is_set(): break
    yield chunk
```

---

## 17. Key Takeaways

### Persistence
| Concept | Essence |
|---------|---------|
| **Definition** | Save & restore workflow state over time (all intermediate states) |
| **Core Component** | Checkpointer (Memory, SQLite, PostgreSQL) |
| **Isolation Unit** | Thread (`thread_id` in config) |
| **Enables** | Short-term memory, Fault tolerance, HITL, Time travel |
| **Time Travel** | `get_state_history()`, `update_state()`, branch from any checkpoint |
| **HITL Requirement** | Checkpointer REQUIRED for `interrupt()`/`Command(resume=...)` |

### Streaming
| Concept | Essence |
|---------|---------|
| **Definition** | Token-by-token output as generated (typewriter effect) |
| **LLM Config** | `ChatOpenAI(streaming=True)` |
| **Stream Modes** | `values` (state), `updates` (nodes), `messages` (tokens), `custom` |
| **Frontend** | Streamlit `write_stream`, SSE, WebSocket |
| **Benefits** | Perceived latency, UX, early stop (cost savings), progress visibility |
| **Agent Streaming** | Show tool calls, reasoning steps, not just final answer |

### Combined (Production)
| Concept | Essence |
|---------|---------|
| **Chatbot** | Persistence (history) + Streaming (UX) + HITL (safety) |
| **Long-running** | Checkpoints + resume + streaming progress |
| **Debugging** | Time travel + streaming traces = full observability |

---

## 18. Resources & References

### Official Documentation
- **Persistence:** https://docs.langchain.com/oss/python/langgraph/persistence
- **Streaming:** https://docs.langchain.com/oss/python/langgraph/streaming
- **Human-in-the-Loop:** https://docs.langchain.com/oss/python/langgraph/interrupts
- **Checkpointers:** https://docs.langchain.com/oss/python/langgraph/checkpointers
- **Time Travel:** https://docs.langchain.com/oss/python/langgraph/time-travel
