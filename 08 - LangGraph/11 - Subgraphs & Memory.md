# LangGraph Lecture 11: Subgraphs & Memory

## 1. Overview: Modularity & Memory — Two Pillars of Production Agents

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    SUBGRAPHS + MEMORY: SCALING AGENTS                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  SUBGRAPHS (Structure)                  MEMORY (State over Time)            │
│  ─────────────────────                  ────────────────────────            │
│                                                                             │
│  • Break complex graphs into modules    • Preserve context across turns     │
│  • Isolate agent responsibilities       • Enable learning & adaptation      │
│  • Enable multi-agent architectures     • Support personalization           │
│  • Reuse components across projects     • Handle long-running tasks         │
│  • Failure isolation                    • Conversation continuity           │
│                                                                             │
│  TOGETHER: Build scalable, stateful, maintainable agentic systems!          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## PART A: SUBGRAPHS IN LANGGRAPH

---

## 2. What Are Subgraphs? — Conceptual Foundation

### 2.1 Definition

> **Subgraph in LangGraph** = A graph embedded as a node within another (parent) graph. It encapsulates its own nodes, edges, state, tools, and logic — executing as a single unit within the parent workflow.

```
SUBGRAPH CONCEPT:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│                        PARENT GRAPH                                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  START → [Node A] → [Node B] → [SUBGRAPH NODE] → [Node C] → END         │
│                           │                                             │
│                           ▼                                             │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │                    SUBGRAPH (Child Graph)                       │    │
│  │  ┌─────────┐    ┌─────────┐    ┌─────────┐                      │    │
│  │  │ Node 1  │───▶│ Node 2  │───▶│ Node 3  │                      │    │
│  │  └─────────┘    └─────────┘    └─────────┘                      │    │
│  │       │             │             │                             │    │
│  │       ▼             ▼             ▼                             │    │
│  │  Own State,      Own Tools,      Own Logic,                     │    │
│  │  Own Memory,     Own Retries,    Own Guardrails                 │    │
│  │  Own Evaluation                                                 │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### 2.2 The Evolution: From Simple to Complex

```
EVOLUTION OF AGENT COMPLEXITY:
─────────────────────────────────────────────────────────────────────────────
PHASE 1: SIMPLE CHATBOT           PHASE 2: TOOL-ENABLED AGENT
───────────────────               ──────────────────────────
User → LLM → Response             User → LLM → Tool → LLM → Response

PHASE 3: COMPLEX WORKFLOW         PHASE 4: SUBGRAPH ARCHITECTURE
─────────────────────────         ──────────────────────────────
User → Graph (many nodes)         User → Parent Graph
                                   │
                    ┌──────────────┼──────────────┐
                    ▼              ▼              ▼
               [Subgraph A]    [Subgraph B]    [Subgraph C]
               (Coding)        (Testing)       (Deploy)
               Own tools       Own tools       Own tools
               Own state       Own state       Own state
```

---

## 3. Why Subgraphs? — The Need for Modularity

### 3.1 Real-World Example: Software Development Agent

```
SOFTWARE DEVELOPMENT AGENT — MONOLITHIC vs SUBGRAPH:
─────────────────────────────────────────────────────────────────────────────

MONOLITHIC GRAPH (Nightmare):
─────────────────────────────
Single graph with 50+ nodes:
├── Plan feature
├── Backend: Design API → Write code → Write tests → Run tests → Fix bugs
├── Frontend: Design UI → Write components → Style → Test → Fix
├── Integration: Merge → Integration tests → Fix conflicts
├── Code Review: Security → Performance → Style → Approve
├── Deploy: Build → Staging → Smoke tests → Production
├── Monitor: Logs → Metrics → Alerts → Rollback
│
PROBLEMS:
✗ 5000+ lines of graph definition
✗ Impossible to debug
✗ Can't reuse backend logic for frontend
✗ One bug crashes entire pipeline
✗ Team can't work in parallel

─────────────────────────────────────────────────────────────────────────────

SUBGRAPH ARCHITECTURE (Clean):
──────────────────────────────
Parent Graph (Orchestrator):
├── [Planning Agent] → Plan
├── [Backend Subgraph] ──▶ Design → Code → Test → Fix (isolated!)
├── [Frontend Subgraph] ─▶ Design → Component → Test → Fix (isolated!)
├── [Integration Subgraph] → Merge → Test → Fix
├── [Code Review Subgraph] → Security → Perf → Style
├── [Deploy Subgraph] → Build → Stage → Smoke → Prod
├── [Monitor Subgraph] → Logs → Metrics → Alerts
│
BENEFITS:
✓ Each subgraph ~50 lines
✓ Debug subgraph in isolation
✓ Reuse backend subgraph for other projects
✓ Failure in frontend doesn't crash backend
✓ Teams work in parallel
```

### 3.2 Core Benefits

| Benefit | Description | Real-World Impact |
|---------|-------------|-------------------|
| **Modularity** | Break complex graphs into focused modules | Like functions in code — single responsibility |
| **Reusability** | Use same subgraph in multiple parents | Backend agent reused across projects |
| **Maintainability** | Debug, update, test in isolation | Fix backend without touching frontend |
| **Failure Isolation** | Error in subgraph ≠ parent crash | Frontend bug doesn't crash backend |
| **State Separation** | Each subgraph has own state | No variable collisions |
| **Team Parallelism** | Teams own subgraphs | Backend team ≠ Frontend team |
| **Observability** | Trace per subgraph | LangSmith traces per agent |

---

## 4. LangGraph-Specific Subgraph Benefits

| Feature | Description |
|---------|-------------|
| **Automatic Checkpointing** | Parent checkpointer → child checkpoints automatically |
| **State Options** | Isolated (separate state) or Shared (parent state) |
| **Streaming** | Stream subgraph outputs independently |
| **Observability** | LangSmith traces show subgraph boundaries |
| **Nested Subgraphs** | Subgraphs within subgraphs (arbitrary depth) |
| **Dynamic Invocation** | Invoke subgraph conditionally from node |

---

## 5. Two Ways to Implement Subgraphs in LangGraph

### 5.1 Mechanism 1: Invoke from Node (Isolated State)

```
MECHANISM 1: INVOKE FROM NODE (Isolated State)
─────────────────────────────────────────────────────────────────────────────
┌────────────────────────────────────────────────────────────────────────┐
│  PARENT GRAPH                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ State: {question: str, answer: str, translated: str}            │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│           │                                                            │
│           ▼                                                            │
│  ┌────────────────────┐                                                │
│  │ generate_answer    │  ← Reads: question                             │
│  │ (Node)             │  → Writes: answer                              │
│  └──────────┬─────────┘                                                │
│             │                                                          │
│             ▼                                                          │
│  ┌───────────────────┐                                                 │
│  │ translate_node    │  ← Creates SUBGRAPH INPUT                       │
│  │ (Node)            │  │ invokes subgraph.invoke({                    │
│  │                   │  │   question: state.question,                  │
│  │                   │  │   answer: state.answer                       │
│  │                   │  │ })                                           │
│  │                   │  │ → Gets SUBGRAPH OUTPUT                       │
│  │                   │  │ → Writes: translated                         │
│  └──────────┬────────┘                                                 │
│             │                                                          │
└─────────────┼──────────────────────────────────────────────────────────┘
              │
              ▼
┌────────────────────────────────────────────────────────────────────────┐
│  SUBGRAPH (Translation) — COMPLETELY ISOLATED STATE                    │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ State: {question: str, answer: str, translated: str}            │   │
│  │ (Separate TypedDict — no shared keys with parent!)              │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│  ┌─────────────┐    ┌─────────────┐                                    │
│  │ translate   │───▶│ format      │                                    │
│  │ text        │    │ output      │                                    │
│  └─────────────┘    └─────────────┘                                    │
│                                                                        │
│  KEY: Parent passes data explicitly → Subgraph returns result          │
│       No automatic state merging!                                      │
└────────────────────────────────────────────────────────────────────────┘
```

**Implementation:**

```python
# ============================================
# MECHANISM 1: INVOKE SUBGRAPH FROM NODE (Isolated State)
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict

# 1. SUBGRAPH STATE (Isolated - own keys)
class TranslationState(TypedDict):
    question: str
    answer: str
    translated: str

# 2. SUBGRAPH NODES
def translate_text(state: TranslationState):
    """Translate answer to Hindi"""
    prompt = f"Translate to Hindi: {state['answer']}"
    translated = llm.invoke(prompt).content
    return {"translated": translated}

def format_output(state: TranslationState):
    """Format final output"""
    return {"translated": f"हिंदी अनुवाद: {state['translated']}"}

# 3. BUILD SUBGRAPH
subgraph = StateGraph(TranslationState)
subgraph.add_node("translate", translate_text)
subgraph.add_node("format", format_output)
subgraph.add_edge(START, "translate")
subgraph.add_edge("translate", "format")
subgraph.add_edge("format", END)

# Compile subgraph
subgraph_app = subgraph.compile()

# ────────────────────────────────────────────────────────────────────────────

# 4. PARENT STATE (Different keys)
class ParentState(TypedDict):
    question: str
    answer: str
    translated: str  # Will store subgraph result

# 5. PARENT NODES
def generate_answer(state: ParentState):
    """Generate initial answer"""
    answer = llm.invoke(f"Answer: {state['question']}").content
    return {"answer": answer}

def translate_node(state: ParentState):
    """Invoke subgraph with explicit input, store result"""
    # EXPLICIT INVOCATION — isolated state
    subgraph_input = {
        "question": state["question"],
        "answer": state["answer"]
    }
    subgraph_result = subgraph_app.invoke(subgraph_input)
    
    # Extract result, store in parent state
    return {"translated": subgraph_result["translated"]}

# 6. BUILD PARENT GRAPH
parent_graph = StateGraph(ParentState)
parent_graph.add_node("generate", generate_answer)
parent_graph.add_node("translate", translate_node)  # Regular node that invokes subgraph

parent_graph.add_edge(START, "generate")
parent_graph.add_edge("generate", "translate")
parent_graph.add_edge("translate", END)

# 7. COMPILE & RUN
app = parent_graph.compile(checkpointer=MemorySaver())

result = app.invoke(
    {"question": "What is the capital of France?"},
    config={"configurable": {"thread_id": "subgraph-demo-1"}}
)
print(result["translated"])
```

### 5.2 Mechanism 2: Subgraph as Node (Shared State)

```
MECHANISM 2: SUBGRAPH AS NODE (Shared State)
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│  PARENT GRAPH — SINGLE SHARED STATE                                     │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ State: {question: str, answer: str, translated: str}            │    │
│  │ (One state for entire hierarchy)                                │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│           │                                                             │
│           ▼                                                             │
│  ┌───────────────────┐                                                  │
│  │ generate_answer   │  → Writes: answer                                │
│  │ (Node)            │                                                  │
│  └──────────┬────────┘                                                  │
│             │                                                           │
│             ▼  ← SUBGRAPH AS NODE (Shared State!)                       │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ SUBGRAPH NODE (Translation Subgraph)                            │    │
│  │                                                                 │    │
│  │  • Reads parent state directly (question, answer)               │    │
│  │  • Writes to parent state directly (translated)                 │    │
│  │  • No explicit invoke — added as node via add_node()            │    │
│  │  • Automatic state merging via reducers                         │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│             │                                                           │
└─────────────┼───────────────────────────────────────────────────────────┘
              │
              ▼
┌────────────────────────────────────────────────────────────────────────┐
│  SUBGRAPH (Translation) — SHARES PARENT STATE                          │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ State: {question: str, answer: str, translated: str}            │   │
│  │ (Same TypedDict as parent — shared keys!)                       │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│  ┌─────────────┐    ┌─────────────┐                                    │
│  │ translate   │───▶│ format      │                                    │
│  │ text        │    │ output      │                                    │
│  └─────────────┘    └─────────────┘                                    │
│                                                                        │
│  KEY: Single state object passed through — automatic merging!          │
└────────────────────────────────────────────────────────────────────────┘
```

**Implementation:**

```python
# ============================================
# MECHANISM 2: SUBGRAPH AS NODE (Shared State)
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict

# 1. SINGLE SHARED STATE (Used by both parent and subgraph)
class SharedState(TypedDict):
    question: str
    answer: str
    translated: str

# 2. SUBGRAPH NODES (Operate on SharedState directly)
def translate_text(state: SharedState):
    """Translate answer to Hindi"""
    prompt = f"Translate to Hindi: {state['answer']}"
    translated = llm.invoke(prompt).content
    return {"translated": translated}

def format_output(state: SharedState):
    """Format final output"""
    return {"translated": f"हिंदी अनुवाद: {state['translated']}"}

# 3. BUILD SUBGRAPH (Uses SharedState)
subgraph = StateGraph(SharedState)
subgraph.add_node("translate", translate_text)
subgraph.add_node("format", format_output)
subgraph.add_edge(START, "translate")
subgraph.add_edge("translate", "format")
subgraph.add_edge("format", END)

# Compile subgraph (will be used as node)
subgraph_app = subgraph.compile()

# ────────────────────────────────────────────────────────────────────────────

# 4. PARENT GRAPH (Uses SAME SharedState)
parent_graph = StateGraph(SharedState)

# Parent node
def generate_answer(state: SharedState):
    answer = llm.invoke(f"Answer: {state['question']}").content
    return {"answer": answer}

# 5. ADD SUBGRAPH AS NODE (Key difference!)
parent_graph.add_node("generate", generate_answer)
parent_graph.add_node("translate_subgraph", subgraph_app)  # ← SUBGRAPH AS NODE!

# Edges
parent_graph.add_edge(START, "generate")
parent_graph.add_edge("generate", "translate_subgraph")  # Subgraph executes here
parent_graph.add_edge("translate_subgraph", END)

# 6. COMPILE & RUN
app = parent_graph.compile(checkpointer=MemorySaver())

result = app.invoke(
    {"question": "What is the capital of France?"},
    config={"configurable": {"thread_id": "shared-state-demo-1"}}
)
print(result["translated"])
```

---

## 6. Comparison: Isolated vs Shared State

| Aspect | Mechanism 1: Invoke from Node | Mechanism 2: Subgraph as Node |
|--------|------------------------------|-------------------------------|
| **State** | Isolated (separate TypedDict) | Shared (single TypedDict) |
| **Data Flow** | Explicit input/output | Automatic via shared state |
| **Coupling** | Loose (explicit interface) | Tight (shared state schema) |
| **Reusability** | High (self-contained) | Medium (depends on parent state) |
| **Debugging** | Easier (isolated) | Harder (shared state) |
| **Use Case** | Independent agents, different schemas | Tightly coupled workflows |
| **Invocation** | `subgraph_app.invoke(input)` | Added as node: `add_node("name", subgraph_app)` |

### When to Use Which?

```
DECISION GUIDE:
─────────────────────────────────────────────────────────────────────────────
USE MECHANISM 1 (Invoke from Node) WHEN:
✓ Subgraph has completely different state schema
✓ Subgraph is reusable across different parents
✓ Need clear API boundary (input/output contract)
✓ Subgraph might run independently
✓ Different team owns subgraph

USE MECHANISM 2 (Subgraph as Node) WHEN:
✓ Subgraph is tightly coupled to parent workflow
✓ Same state schema makes sense
✓ Want automatic state merging
✓ Simple translation/transform subgraph
✓ Rapid prototyping
```

---

## 7. Advanced Subgraph Patterns

### 7.1 Nested Subgraphs (Arbitrary Depth)

```python
# NESTED SUBGRAPHS: Grandparent → Parent → Child
# ────────────────────────────────────────────────────────────────────────────

# Level 3: Leaf subgraph (Translation)
translation_subgraph = build_translation_subgraph()

# Level 2: Parent subgraph (Localization = Translate + Format)
localization_subgraph = StateGraph(LocalizationState)
localization_subgraph.add_node("translate", translation_subgraph)  # Subgraph as node!
localization_subgraph.add_node("format", format_output)
localization_subgraph.add_edge(START, "translate")
localization_subgraph.add_edge("translate", "format")
localization_subgraph.add_edge("format", END)

# Level 1: Grandparent (Full pipeline)
main_graph = StateGraph(MainState)
main_graph.add_node("generate", generate_answer)
main_graph.add_node("localize", localization_subgraph.compile())  # Nested!
main_graph.add_node("deliver", deliver_node)
# ... edges

# Arbitrary depth supported!
```

### 7.2 Conditional Subgraph Invocation

```python
# CONDITIONAL SUBGRAPH: Only translate if needed
# ────────────────────────────────────────────────────────────────────────────

def should_translate(state):
    return "translate" if state.get("target_language") else "skip"

def translation_subgraph_node(state):
    if state.get("target_language"):
        return translation_subgraph_app.invoke({
            "text": state["answer"],
            "target_language": state["target_language"]
        })
    return {"translated": state["answer"]}

graph.add_node("translate", translation_subgraph_node)
graph.add_conditional_edges("generate", should_translate, {
    "translate": "translate",
    "skip": "deliver"
})
```

### 7.3 Parallel Subgraphs (Fan-out)

```python
# PARALLEL SUBGRAPHS: Multiple independent agents
# ────────────────────────────────────────────────────────────────────────────

main_graph = StateGraph(State)

# Add multiple subgraphs as parallel nodes
main_graph.add_node("backend_agent", backend_subgraph.compile())
main_graph.add_node("frontend_agent", frontend_subgraph.compile())
main_graph.add_node("test_agent", test_subgraph.compile())

# Fan-out from START
main_graph.add_edge(START, "backend_agent")
main_graph.add_edge(START, "frontend_agent")
main_graph.add_edge(START, "test_agent")

# Fan-in to merge
main_graph.add_edge("backend_agent", "merge")
main_graph.add_edge("frontend_agent", "merge")
main_graph.add_edge("test_agent", "merge")
```

---

## 8. Subgraph Persistence & Observability

### 8.1 Automatic Checkpointing

```python
# PERSISTENCE: Parent checkpointer → Child auto-checkpoints
# ────────────────────────────────────────────────────────────────────────────

from langgraph.checkpoint.sqlite import SqliteSaver

# Parent checkpointer
checkpointer = SqliteSaver.from_conn_string("sqlite:///multi_agent.db")

# Compile subgraph WITHOUT checkpointer (inherits from parent)
subgraph_app = subgraph.compile()  # No checkpointer!

# Compile parent WITH checkpointer
parent_app = parent_graph.compile(checkpointer=checkpointer)

# LangGraph automatically:
# 1. Parent checkpoint saves parent state
# 2. Child checkpoints saved with parent checkpoint ID
# 3. Resume restores entire hierarchy
```

### 8.2 Observability (LangSmith)

```python
# OBSERVABILITY: Traces show subgraph boundaries
# ────────────────────────────────────────────────────────────────────────────

# In LangSmith traces:
# Project → Trace → Child Spans
# 
# Trace: "Main Pipeline"
# ├── Span: "generate_answer" (parent node)
# ├── Span: "backend_subgraph" (subgraph)
# │   ├── Span: "design_api" (child node)
# │   ├── Span: "write_code" (child node)
# │   └── Span: "run_tests" (child node)
# ├── Span: "frontend_subgraph" (subgraph)
# │   └── ...
# └── Span: "merge_results" (parent node)

# Benefits:
# - Clear hierarchy in traces
# - Debug subgraph in isolation
# - Latency per agent
# - Token usage per agent
```

### 8.3 Streaming Subgraph Outputs

```python
# STREAMING: Stream from subgraph independently
# ────────────────────────────────────────────────────────────────────────────

# Stream from parent (includes subgraph events)
async for update in parent_app.astream(input, config, stream_mode="updates"):
    for node, output in update.items():
        if node.startswith("backend_subgraph:"):
            print(f"[Backend] {output}")
        elif node.startswith("frontend_subgraph:"):
            print(f"[Frontend] {output}")

# Or stream subgraph directly
async for chunk in backend_subgraph_app.astream(input, config, stream_mode="messages"):
    print(chunk.content, end="")
```

---

## 9. Best Practices for Subgraphs

| Practice | Description |
|----------|-------------|
| **Single Responsibility** | Each subgraph = one agent = one clear goal |
| **Clear Interface** | Define input/output schema (TypedDict) |
| **Stateless When Possible** | Subgraph reads input, writes output, no side effects |
| **Own Checkpointer** | Only parent needs checkpointer; children inherit |
| **Error Handling** | Subgraph handles own errors; parent handles subgraph failures |
| **Documentation** | Document subgraph interface (inputs/outputs/behavior) |
| **Testing** | Test subgraph in isolation before integrating |
| **Versioning** | Version subgraphs independently |

---

## PART B: MEMORY IN LANGGRAPH

---

## 10. Memory Fundamentals: First Principles

### 10.1 The Core Problem

> **"An LLM at inference is just a parameterized math function."**
> 
> `y = f(x; θ)` where:
> - `x` = user input (changes every call)
> - `θ` = model parameters (fixed after training)
> - `y` = output

> **LLMs have NO built-in memory.** Every call is independent: `f(x₁) ≠ f(x₂)` even if `x₁ ≈ x₂`.

```
THE MEMORY PROBLEM:
─────────────────────────────────────────────────────────────────────────────
WITHOUT MEMORY:
─────────────────
Turn 1: User: "Hi, I'm Alice"     → Bot: "Hello Alice!"
Turn 2: User: "What's my name?"   → Bot: "I don't know!" ❌

WITH MEMORY:
──────────────
Turn 1: User: "Hi, I'm Alice"     → Bot: "Hello Alice!" [Store: name=Alice]
Turn 2: User: "What's my name?"   → Bot: "You're Alice!" ✅
```

### 10.2 Memory as Parameterized Function

```
MEMORY = ADDITIONAL PARAMETERS TO THE FUNCTION
─────────────────────────────────────────────────────────────────────────────

WITHOUT MEMORY:          WITH MEMORY:
───────────────          ──────────────
y = f(x; θ)              y = f(x, m; θ)
                         ↑
                   m = memory (context, history, facts)

MEMORY TYPES AS PARAMETERS:
─────────────────────────────────────────────────────────────────────────────
m_short_term  = Conversation history (last N turns)
m_long_term   = User preferences, facts, summaries
m_working     = Current task state, intermediate results
m_episodic    = Past experiences, episodes
m_semantic    = Facts, knowledge, concepts
```

---

## 11. Memory Types in LangGraph

### 11.1 Memory Taxonomy

| Memory Type | Duration | Scope | LangGraph Implementation |
|-------------|----------|-------|-------------------------|
| **Short-term** | Session | Thread | `MessagesState` + Checkpointer |
| **Long-term** | Cross-session | User/Project | `Store` (semantic/episodic) |
| **Working** | Task | Subgraph/Node | State fields |
| **Episodic** | Indefinite | User | Store with timestamps |
| **Semantic** | Indefinite | Domain | Store with embeddings |

---

## 12. Short-Term Memory: Conversation History

### 12.1 MessagesState + Checkpointer

```python
# SHORT-TERM MEMORY: Built-in with MessagesState + Checkpointer
# ────────────────────────────────────────────────────────────────────────────

from langgraph.graph import MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver

# State automatically includes messages with add_messages reducer
class ChatState(MessagesState):
    # Add custom fields if needed
    user_name: str

# Checkpointer provides persistence across invocations
checkpointer = SqliteSaver.from_conn_string("sqlite:///memory.db")

graph = StateGraph(ChatState)
# ... nodes ...
app = graph.compile(checkpointer=checkpointer)

# Usage: Same thread_id = shared history
config = {"configurable": {"thread_id": "user-123"}}

# Turn 1
app.invoke({"messages": [HumanMessage("Hi, I'm Alice")]}, config=config)
# Bot: "Hello Alice!"

# Turn 2 (different process, same thread_id)
app.invoke({"messages": [HumanMessage("What's my name?")]}, config=config)
# Bot: "Your name is Alice!" ✅
```

### 12.2 Message Reducers

```python
# MESSAGE REDUCERS: How messages accumulate
# ────────────────────────────────────────────────────────────────────────────

from langgraph.graph import add_messages
from typing import Annotated

class State(TypedDict):
    # add_messages: Appends new messages, handles IDs correctly
    messages: Annotated[list, add_messages]
    
    # Custom reducer for summarization
    summary: Annotated[str, custom_summary_reducer]

# Default behavior: Append all messages
# For windowed memory, use custom reducer:
def windowed_messages_reducer(left: list, right: list, window: int = 20):
    """Keep only last N messages"""
    combined = left + right
    return combined[-window:] if len(combined) > window else combined
```

### 12.3 Windowed Memory & Summarization

```python
# WINDOWED MEMORY: Keep only recent context
# ────────────────────────────────────────────────────────────────────────────

async def manage_memory(state):
    """Compress old messages, keep recent"""
    messages = state["messages"]
    
    if len(messages) > 20:
        # Keep system + last 10 messages
        system_msgs = [m for m in messages if m.type == "system"]
        recent = messages[-10:]
        
        # Summarize old messages
        old = messages[:-10]
        summary = await llm.ainvoke(f"Summarize: {old}")
        
        return {
            "messages": system_msgs + [SystemMessage(content=f"Summary: {summary}")] + recent
        }
    return {}

# Add as periodic node or hook
```

---

## 13. Long-Term Memory: Cross-Session Persistence

### 13.1 Store API (LangGraph 0.2+)

```python
# LONG-TERM MEMORY: Store API (Cross-session)
# ────────────────────────────────────────────────────────────────────────────

from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore

# In-memory (development)
store = InMemoryStore()

# PostgreSQL (production)
store = PostgresStore.from_conn_string("postgresql://...")

# Store structure: (namespace, key) → value
# Namespaces: ("user", "user-123"), ("project", "proj-1"), etc.

# SAVE: User preference
await store.aput(
    ("preferences", "user-123"),
    "writing_style",
    {"tone": "professional", "length": "concise", "format": "markdown"}
)

# LOAD: Retrieve preference
style = await store.aget(("preferences", "user-123"), "writing_style")

# SEARCH: Semantic search with embeddings
results = await store.asearch(
    ("knowledge", "user-123"),
    query="How to optimize SQL queries",
    k=5
)
```

### 13.2 Memory Patterns

```python
# MEMORY PATTERNS IN PRACTICE
# ────────────────────────────────────────────────────────────────────────────

# 1. USER PROFILE MEMORY
class UserProfileMemory:
    def __init__(self, store, user_id):
        self.store = store
        self.namespace = ("profile", user_id)
    
    async def save_preference(self, key, value):
        await self.store.aput(self.namespace, key, value)
    
    async def get_preference(self, key, default=None):
        return await self.store.aget(self.namespace, key) or default

# 2. EPISODIC MEMORY (Conversations)
class EpisodicMemory:
    def __init__(self, store, user_id):
        self.store = store
        self.namespace = ("episodes", user_id)
    
    async def save_episode(self, episode_id, data):
        await self.store.aput(self.namespace, episode_id, {
            **data,
            "timestamp": datetime.now().isoformat()
        })
    
    async def search_episodes(self, query, k=5):
        return await self.store.asearch(self.namespace, query, k=k)

# 3. SEMANTIC MEMORY (Facts/Knowledge)
class SemanticMemory:
    def __init__(self, store, domain):
        self.store = store
        self.namespace = ("semantic", domain)
    
    async def learn_fact(self, fact_id, fact):
        await self.store.aput(self.namespace, fact_id, fact)
    
    async def recall(self, query, k=5):
        return await self.store.asearch(self.namespace, query, k=k)
```

---

## 14. Working Memory: Task-Level State

```python
# WORKING MEMORY: Task-level state within subgraph
# ────────────────────────────────────────────────────────────────────────────

class CodingAgentState(TypedDict):
    # Working memory fields
    current_file: str
    current_plan: list
    completed_steps: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]
    context: dict  # Files read, symbols found, etc.

def plan_node(state):
    """Plan the coding task"""
    plan = create_plan(state["task"])
    return {
        "current_plan": plan,
        "completed_steps": [],
        "context": {"files_to_modify": []}
    }

def execute_step(state):
    """Execute one step, update working memory"""
    step = state["current_plan"][len(state["completed_steps"])]
    result = execute(step)
    
    return {
        "completed_steps": [step],
        "context": {
            **state["context"],
            f"step_{len(state['completed_steps'])}_result": result
        }
    }

def should_continue(state):
    return "execute" if len(state["completed_steps"]) < len(state["current_plan"]) else "done"
```

---

## 15. Memory Architecture: Complete Picture

```
COMPLETE MEMORY ARCHITECTURE IN LANGGRAPH:
─────────────────────────────────────────────────────────────────────────────
┌────────────────────────────────────────────────────────────────────────┐
│                         MEMORY HIERARCHY                               │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ SHORT-TERM (Session)                                            │   │
│  │ • MessagesState + Checkpointer                                  │   │
│  │ • Windowed (last N) / Summarized                                │   │
│  │ • Thread-scoped (thread_id)                                     │   │
│  │ • Auto-persisted per turn                                       │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                   │
│                                    ▼                                   │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ WORKING MEMORY (Task)                                           │   │
│  │ • Subgraph state fields                                         │   │
│  │ • Plan, progress, intermediate results                          │   │
│  │ • Scoped to subgraph execution                                  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                   │
│                                    ▼                                   │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ LONG-TERM (Cross-session)                                       │   │
│  │ • Store API (InMemoryStore, PostgresStore)                      │   │
│  │ • Namespaces: (user, id), (project, id), (domain, name)         │   │
│  │ • Semantic search with embeddings                               │   │
│  │ • Episodic (timestamped episodes)                               │   │
│  │ • User profiles, preferences, facts                             │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                        │
│  ACCESS PATTERNS:                                                      │
│  • Short-term: Automatic (MessagesState + checkpointer)                │
│  • Working: Explicit in subgraph state                                 │
│  • Long-term: Explicit Store API calls (aput, aget, asearch)           │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 16. Complete Example: Agent with Full Memory Stack

```python
# ============================================
# COMPLETE AGENT: SHORT-TERM + WORKING + LONG-TERM
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.postgres import PostgresStore
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages
import operator

# ────────────────────────────────────────────────────────────────────────────

# 1. STORE SETUP (Long-term)
store = PostgresStore.from_conn_string("postgresql://...")
# store = InMemoryStore()  # For dev

# ────────────────────────────────────────────────────────────────────────────

# 2. STATE (All memory levels)
class AgentState(TypedDict):
    # SHORT-TERM: Conversation history
    messages: Annotated[list, add_messages]
    
    # WORKING: Current task state
    current_task: str
    plan: list
    progress: Annotated[list, operator.add]
    context: dict
    
    # LONG-TERM: Retrieved from store
    user_preferences: dict
    relevant_facts: list

# ────────────────────────────────────────────────────────────────────────────

# 3. NODES WITH MEMORY INTEGRATION

async def load_user_context(state, store):
    """Load long-term memory at start"""
    # Get user_id from thread config
    # In real app: extract from config
    user_id = "user-123"
    
    # Load preferences
    prefs = await store.aget(("profile", user_id), "preferences") or {}
    
    # Search relevant facts
    facts = await store.asearch(
        ("knowledge", user_id),
        query=state["messages"][-1].content if state["messages"] else "",
        k=3
    )
    
    return {
        "user_preferences": prefs,
        "relevant_facts": [f.value for f in facts]
    }

def create_plan(state):
    """Create plan using short-term + long-term memory"""
    # LLM sees: messages + user_preferences + relevant_facts
    prompt = f"""
    User preferences: {state.get('user_preferences', {})}
    Relevant knowledge: {state.get('relevant_facts', [])}
    Conversation: {state['messages']}
    
    Create a plan for: {state['messages'][-1].content}
    """
    plan = llm.invoke(prompt).content
    return {"plan": plan.split("\n"), "progress": [], "context": {}}

def execute_step(state):
    """Execute step with working memory"""
    step = state["plan"][len(state["progress"])]
    
    # Execute with context
    result = execute_with_context(step, state["context"])
    
    # Update working memory
    return {
        "progress": [step],
        "context": {
            **state["context"],
            f"step_{len(state['progress'])}": result
        }
    }

async def save_learning(state, store):
    """Save insights to long-term memory"""
    user_id = "user-123"
    
    # Save new preference detected
    if "new_preference" in state["context"]:
        await store.aput(
            ("profile", user_id),
            "preferences",
            {**state["user_preferences"], **state["context"]["new_preference"]}
        )
    
    # Save episode
    await store.aput(
        ("episodes", user_id),
        f"episode_{datetime.now().timestamp()}",
        {
            "task": state["current_task"],
            "plan": state["plan"],
            "outcome": "completed",
            "timestamp": datetime.now().isoformat()
        }
    )
    return {}

# ────────────────────────────────────────────────────────────────────────────

# 4. BUILD GRAPH
graph = StateGraph(AgentState)

graph.add_node("load_context", load_user_context)
graph.add_node("plan", create_plan)
graph.add_node("execute", execute_step)
graph.add_node("save_learning", save_learning)

graph.add_edge(START, "load_context")
graph.add_edge("load_context", "plan")
graph.add_edge("plan", "execute")
graph.add_conditional_edges("execute", 
    lambda s: "execute" if len(s["progress"]) < len(s["plan"]) else "save_learning",
    {"execute": "execute", "save_learning": "save_learning"}
)
graph.add_edge("save_learning", END)

# ────────────────────────────────────────────────────────────────────────────

# 5. COMPILE WITH ALL MEMORY LAYERS
checkpointer = SqliteSaver.from_conn_string("sqlite:///agent_memory.db")
app = graph.compile(
    checkpointer=checkpointer,  # Short-term memory
    store=store                 # Long-term memory
)

# ────────────────────────────────────────────────────────────────────────────

# 6. RUN
config = {
    "configurable": {
        "thread_id": "user-123-session-1"  # Short-term scope
    }
}

# First session
result = await app.ainvoke({
    "messages": [HumanMessage("I prefer concise answers")],
    "current_task": "Explain quantum computing"
}, config=config)

# Second session (different thread, same user - long-term memory works!)
config2 = {"configurable": {"thread_id": "user-123-session-2"}}
result = await app.ainvoke({
    "messages": [HumanMessage("What did I say about my preferences?")],
    "current_task": "Recall preference"
}, config=config2)
# Bot recalls: "You prefer concise answers" ✅
```

---

## 17. Memory + Subgraph Integration

```python
# MEMORY IN SUBGRAPHS: Each subgraph can have own memory scope
# ────────────────────────────────────────────────────────────────────────────

# PARENT GRAPH STATE
class ParentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
    # Shared long-term memory
    user_profile: dict

# SUBGRAPH STATE (Own working memory + access to parent long-term)
class CodingSubgraphState(TypedDict):
    # Inherited from parent (via shared state or explicit passing)
    messages: Annotated[list, add_messages]
    user_id: str
    user_profile: dict
    
    # Own working memory
    current_file: str
    plan: list
    completed_steps: Annotated[list, operator.add]
    context: dict

# SUBGRAPH NODES WITH MEMORY
async def coding_load_context(state, store):
    """Load project-specific long-term memory"""
    project_facts = await store.asearch(
        ("projects", state["user_id"]),
        query=state["messages"][-1].content,
        k=5
    )
    return {"relevant_facts": [f.value for f in project_facts]}

def coding_plan(state):
    """Plan with project context"""
    # Uses: messages + user_profile + relevant_facts
    pass

def coding_execute(state):
    """Execute with working memory"""
    # Updates: current_file, plan, completed_steps, context
    pass

# Subgraph compilation
coding_subgraph = StateGraph(CodingSubgraphState)
coding_subgraph.add_node("load_context", coding_load_context)
coding_subgraph.add_node("plan", coding_plan)
coding_subgraph.add_node("execute", coding_execute)
# ...

# Parent uses subgraph
parent_graph.add_node("code_agent", coding_subgraph.compile())
```

---

## 18. Quick Reference: Subgraphs & Memory Cheat Sheet

```python
# ============================================
# SUBGRAPHS QUICK REFERENCE
# ============================================

# MECHANISM 1: Invoke from Node (Isolated State)
subgraph_app = subgraph.compile()
def parent_node(state):
    result = subgraph_app.invoke({"input": state["data"]})
    return {"result": result["output"]}

# MECHANISM 2: Subgraph as Node (Shared State)
parent_graph.add_node("subgraph", subgraph_app)  # Add compiled subgraph as node

# NESTED SUBGRAPHS
parent_graph.add_node("sub", child_subgraph.compile())

# PARALLEL SUBGRAPHS
graph.add_edge(START, "sub1")
graph.add_edge(START, "sub2")
graph.add_edge("sub1", "merge")
graph.add_edge("sub2", "merge")

# PERSISTENCE
checkpointer = SqliteSaver("sqlite:///db")
app = parent_graph.compile(checkpointer=checkpointer)  # Children inherit

# STREAMING
async for chunk in subgraph_app.astream(input, config, stream_mode="messages"):
    print(chunk.content)

# ============================================
# MEMORY QUICK REFERENCE
# ============================================

# SHORT-TERM (Automatic)
class State(MessagesState): pass
app = graph.compile(checkpointer=SqliteSaver("sqlite:///mem.db"))
config = {"configurable": {"thread_id": "user-123"}}

# WINDOWED MEMORY
def windowed_reducer(left, right, window=20):
    return (left + right)[-window:]

# WORKING MEMORY (Subgraph state)
class SubgraphState(TypedDict):
    plan: list
    progress: Annotated[list, operator.add]
    context: dict

# LONG-TERM (Store API)
from langgraph.store.postgres import PostgresStore
store = PostgresStore.from_conn_string("postgresql://...")

# Save
await store.aput(("namespace", "key"), "subkey", {"data": "value"})

# Load
value = await store.aget(("namespace", "key"), "subkey")

# Search (semantic)
results = await store.asearch(("namespace", "key"), query="query", k=5)

# COMPILE WITH STORE
app = graph.compile(checkpointer=checkpointer, store=store)

# In node:
async def my_node(state, store):
    await store.aput(("ns", "key"), "k", "v")
    value = await store.aget(("ns", "key"), "k")

# NAMESPACES
("user", "user-123")           # User-scoped
("project", "proj-1")          # Project-scoped
("episodes", "user-123")       # Episodic memory
("semantic", "domain")         # Domain knowledge
("preferences", "user-123")    # User preferences
```

---

## 19. Key Takeaways

### Subgraphs
| Concept | Essence |
|---------|---------|
| **Definition** | Graph embedded as node in parent graph |
| **Two Mechanisms** | 1) Invoke from node (isolated state) 2) Subgraph as node (shared state) |
| **Core Benefits** | Modularity, Reusability, Maintainability, Failure Isolation, Team Parallelism |
| **LangGraph Features** | Auto checkpointing, Streaming, Observability, Nested subgraphs |
| **Best Practice** | Single responsibility, clear interface, test in isolation |

### Memory
| Concept | Essence |
|---------|---------|
| **Core Problem** | LLMs are stateless: `y = f(x; θ)` — no memory between calls |
| **Three Layers** | Short-term (session), Working (task), Long-term (cross-session) |
| **Short-term** | `MessagesState` + `Checkpointer` + `thread_id` |
| **Working** | Subgraph state fields (plan, progress, context) |
| **Long-term** | `Store` API with namespaces + semantic search |
| **Integration** | `graph.compile(checkpointer=..., store=...)` |
| **Scopes** | Thread (short-term), Subgraph (working), User/Project (long-term) |

### Combined Power
| Concept | Essence |
|---------|---------|
| **Subgraph Memory** | Each agent = subgraph with own working memory + shared long-term |
| **Hierarchical** | Parent coordinates, children execute with own memory |
| **Observability** | LangSmith traces show memory operations per subgraph |
| **Production** | Persistent, scalable, debuggable, maintainable |

---

## 20. Resources & References

### Videos
- **Subgraphs:** https://youtu.be/wcHcocpAoX4
- **Memory:** https://youtu.be/DcPKJrOF9Wo

### Official Documentation
- **Subgraphs:** https://docs.langchain.com/oss/python/langgraph/subgraphs
- **Memory/Store:** https://docs.langchain.com/oss/python/langgraph/memory
- **Checkpointers:** https://docs.langchain.com/oss/python/langgraph/checkpointers
- **Persistence:** https://docs.langchain.com/oss/python/langgraph/persistence
