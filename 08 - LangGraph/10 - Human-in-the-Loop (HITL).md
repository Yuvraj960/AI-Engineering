# LangGraph Lecture 10: Human-in-the-Loop (HITL)

---

## 1. What is Human-in-the-Loop (HITL)?

### 1.1 Definition

> **HITL (Human-in-the-Loop)** is an approach in AI systems where a human actively participates at critical points of the AI workflow to **supervise, approve, correct, or guide** the model's output.

> **Think of HITL as putting a human checkpoint inside an AI pipeline** so that important decisions are not made autonomously by the model.

```
HITL CONCEPT:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│                    AI PIPELINE WITH HITL                                │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│ Input → [AI Processing] → 🛑 HUMAN CHECKPOINT → [AI Continues] → Output │
│                      │                  │                               │
│                      │                  ├── Approve                     │
│                      │                  ├── Reject                      │
│                      │                  ├── Modify                      │
│                      │                  └── Escalate                    │
│                      ▼                                                  │
│              [Decision based on human judgment]                         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Why HITL? The Autonomy Paradox

```
AUTONOMY vs. HITL:
─────────────────────────────────────────────────────────────────────────────
AGENTIC AI GOAL:          REALITY:
─────────────────         ────────
Full autonomy             LLMs are NOT perfect
No human intervention     • Misinterpret user goals
Automatic decisions       • Ambiguity in queries
24/7 operation            • Hallucinations
                          • Ethical judgment needed
                          • Financial/legal accountability

SOLUTION: HITL
──────────────
Human checkpoints at critical decision points
NOT full human control — targeted intervention
```

---

## 2. Two Core Reasons for HITL

### 2.1 Reason 1: System Reliability (Accuracy & Helpfulness)

> **LLMs today are not perfect.** They struggle with:
> - **Misinterpretation** of user goals
> - **Ambiguity** in user queries
> - **Hallucinations** (confident false outputs)

```
AMBIGUITY EXAMPLE:
─────────────────────────────────────────────────────────────────────────────
User: "Book flight tickets for next Friday"
Today: Monday

LLM CONFUSION:
├── Interpretation A: This week's Friday (4 days away)
└── Interpretation B: Next week's Friday (11 days away)

WITHOUT HITL: LLM guesses → 50% chance of wrong booking
WITH HITL:    System asks → "This Friday or next Friday?" → Correct booking
```

### 2.2 Reason 2: Accountability

> **AI systems cannot be held accountable.** When things go wrong:
> - You cannot blame an LLM (it has no legal/financial liability)
> - Organizations need human accountability for decisions
> - Regulatory compliance requires human oversight

```
ACCOUNTABILITY EXAMPLES:
─────────────────────────────────────────────────────────────────────────────
1. EMAIL AUTO-REPLY (Google/Gmail)
   Without HITL: AI generates + sends → User gets wrong reply → Google blamed
   With HITL:    AI generates → Human reviews → Human approves → Sent

2. FINANCIAL PAYMENTS
   Without HITL: AI processes $10,000 instead of $1,000 → Customer furious
   With HITL:    AI prepares payment → Human confirms amount → Executed

3. FILE DELETION
   Without HITL: AI deletes 30-day unused files → Deletes current project files
   With HITL:    AI identifies files → Human reviews list → Confirms deletion
```

---

## 3. Benefits of HITL

| Benefit | Description | Example |
|---------|-------------|---------|
| **Accuracy** | Human catches LLM errors | Invoice: LLM reads ₹12,000 instead of ₹1,200 → Human corrects |
| **Safety** | Prevents destructive actions | Delete unused files → Human sees project files in list → Prevents loss |
| **Ethical Alignment** | Human judgment on sensitive cases | Angry customer email → AI draft lacks empathy → Human adds empathy |
| **Trust** | Users trust system with human oversight | "Approve before payment" → Customer feels secure |
| **Compliance** | Meets regulatory requirements | Financial services require human approval |

---

## 4. Common HITL Patterns

```
COMMON HITL PATTERNS:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────┬─────────────────────────────────────────────────────┐
│ Pattern             │ Description                                         │
├─────────────────────┼─────────────────────────────────────────────────────┤
│ ACTION APPROVAL     │ Human must approve before execution                 │
│                     │ (payments, deletions, bookings, emails)             │
├─────────────────────┼─────────────────────────────────────────────────────┤
│ OUTPUT REVIEW       │ Human reviews AI output before finalizing           │
│                     │ (emails, reports, code, translations)               │
├─────────────────────┼─────────────────────────────────────────────────────┤
│ AMBIGUITY           │ AI asks human to clarify ambiguous requests         │
│ CLARIFICATION       │ ("This Friday or next Friday?")                     │
├─────────────────────┼─────────────────────────────────────────────────────┤
│ ESCALATION          │ AI escalates to human agent for complex cases       │
│                     │ (customer complaints, edge cases)                   │
├─────────────────────┼─────────────────────────────────────────────────────┤
│ FEEDBACK/CORRECTION │ Human corrects AI output for learning               │
│                     │ (RLHF, active learning)                             │
└─────────────────────┴─────────────────────────────────────────────────────┘
```

---

## 5. HITL in LangGraph: Core Concepts

### 5.1 Key Primitives

| Primitive | Purpose | Key Insight |
|-----------|---------|-------------|
| **`interrupt()`** | Pauses graph execution at a node | Returns control to caller with payload |
| **`Command(resume=...)`** | Resumes execution with human input | Passes human decision back into graph |
| **Checkpointer** | Persists state at interruption point | Required for HITL (MemorySaver, SQLite, Postgres) |
| **State** | Carries data through pause/resume | Human decision stored in state |

### 5.2 HITL Execution Flow

```
LANGGRAPH HITL FLOW:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────────────────────────────────────────────────────────┐
│  1. GRAPH EXECUTES                                                      │
│     │                                                                   │
│     ▼                                                                   │
│  2. NODE CALLS interrupt({question, data, options})                     │
│     │                                                                   │
│     ▼                                                                   │
│  3. EXECUTION PAUSES — State saved to checkpointer                      │
│     │                                                                   │
│     ▼                                                                   │
│  4. CONTROL RETURNS TO CALLER (with interrupt payload)                  │
│     │                                                                   │
│     ▼                                                                   │
│  5. HUMAN REVIEWS & DECIDES (external: UI, CLI, API)                    │
│     │                                                                   │
│     ▼                                                                   │
│  6. CALLER RESUMES: app.invoke(Command(resume=decision), config)        │
│     │                                                                   │
│     ▼                                                                   │
│  7. GRAPH CONTINUES from interrupt point with decision in state         │
│     │                                                                   │
│     ▼                                                                   │
│  8. NEXT NODES EXECUTE with human decision available                    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 6. Basic HITL Implementation

### 6.1 Minimal Example

```python
# ============================================
# BASIC HITL IN LANGGRAPH (Minimal Example)
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from typing import TypedDict

# 1. STATE
class HITLState(TypedDict):
    user_input: str
    human_decision: str
    result: str

# 2. NODES
def process_input(state: HITLState):
    """Process user input, then ask for confirmation."""
    user_input = state["user_input"]
    
    # Simulate some processing
    processed = f"Processed: {user_input.upper()}"
    
    # HITL: Ask human to approve
    decision = interrupt({
        "question": f"Approve this processing?\nInput: {user_input}\nOutput: {processed}",
        "options": ["approve", "reject", "modify"]
    })
    
    return {"human_decision": decision}

def execute_action(state: HITLState):
    """Execute based on human decision."""
    decision = state["human_decision"]
    
    if decision == "approve":
        return {"result": "✅ Action approved and executed!"}
    elif decision == "reject":
        return {"result": "❌ Action rejected by human."}
    elif decision == "modify":
        return {"result": "✏️ Human requested modification."}
    else:
        return {"result": f"❓ Unknown decision: {decision}"}

# 3. GRAPH
graph = StateGraph(HITLState)
graph.add_node("process", process_input)
graph.add_node("execute", execute_action)
graph.add_edge(START, "process")
graph.add_edge("process", "execute")
graph.add_edge("execute", END)

# 4. COMPILE WITH CHECKPOINTER (REQUIRED!)
checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

# 5. RUN
config = {"configurable": {"thread_id": "hitl-demo-1"}}

# First invocation - pauses at interrupt
result = app.invoke({"user_input": "Delete all temporary files"})
print(f"Interrupt received: {result['__interrupt__']}")

# Human decides...
decision = "approve"  # In real app: from UI/CLI

# Resume with human decision
result = app.invoke(Command(resume=decision), config=config)
print(f"Final result: {result['result']}")
```

### 6.2 Interrupt Payload Structure

```python
# interrupt() PAYLOAD - What gets returned to caller
interrupt_payload = {
    "question": "Approve this action?",
    "context": {
        "action": "delete_files",
        "files": ["temp1.txt", "temp2.txt", "project.py"],
        "risk": "high"
    },
    "options": ["approve", "reject", "review"],
    "metadata": {
        "user_id": "user-123",
        "timestamp": "2025-01-15T10:30:00Z",
        "node": "confirm_deletion"
    }
}

# Caller receives this in result['__interrupt__']
# Caller resumes with: Command(resume={"choice": "approve", "notes": "Looks good"})
```

---

## 7. Advanced HITL: Tool-Using Chatbot (Stock Purchase)

### 7.1 Complete Example: Stock Purchase with Approval

```python
# ============================================
# ADVANCED HITL: STOCK PURCHASE CHATBOT
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages
import json

# 1. TOOLS
@tool
def get_stock_price(symbol: str) -> str:
    """Get current stock price (mock implementation)."""
    # In real app: use yfinance or API
    mock_prices = {"AAPL": 175.50, "GOOGL": 142.30, "TSLA": 248.90, "MSFT": 378.20}
    price = mock_prices.get(symbol.upper(), 100.00)
    return json.dumps({"symbol": symbol.upper(), "price": price})

@tool
def purchase_stock(symbol: str, quantity: int) -> str:
    """
    Purchase stock - REQUIRES HUMAN APPROVAL via interrupt.
    This tool pauses execution for human confirmation.
    """
    # This tool is called by LLM, but we interrupt BEFORE actual purchase
    # The interrupt happens in the tool node, not here
    return f"Purchase request queued for {quantity} shares of {symbol}"

tools = [get_stock_price, purchase_stock]

# 2. LLM WITH TOOLS
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# 3. STATE
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

# 4. NODES
def chatbot(state: ChatState):
    """Main chat node - LLM decides tool usage."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# CUSTOM TOOL NODE WITH HITL FOR PURCHASE
class HITLToolNode(ToolNode):
    """ToolNode that interrupts for purchase approval."""
    
    async def ainvoke(self, state, config=None):
        # Check if purchase_stock tool is being called
        last_message = state["messages"][-1]
        
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            for tool_call in last_message.tool_calls:
                if tool_call["name"] == "purchase_stock":
                    # INTERRUPT FOR HUMAN APPROVAL
                    decision = interrupt({
                        "type": "purchase_approval",
                        "symbol": tool_call["args"]["symbol"],
                        "quantity": tool_call["args"]["quantity"],
                        "message": f"Confirm purchase of {tool_call['args']['quantity']} shares of {tool_call['args']['symbol']}?"
                    })
                    
                    # Return tool result based on decision
                    if decision == "yes":
                        # In real app: execute actual purchase
                        result = f"✅ Purchased {tool_call['args']['quantity']} shares of {tool_call['args']['symbol']}"
                    else:
                        result = f"❌ Purchase cancelled by user"
                    
                    return {
                        "messages": [ToolMessage(
                            content=result,
                            tool_call_id=tool_call["id"]
                        )]
                    }
        
        # For other tools, proceed normally
        return await super().ainvoke(state, config)

# 5. GRAPH
graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", HITLToolNode(tools))

def should_continue(state):
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "chatbot")

# 6. COMPILE WITH PERSISTENCE (REQUIRED FOR HITL)
checkpointer = SqliteSaver.from_conn_string("sqlite:///hitl_chatbot.db")
app = graph.compile(checkpointer=checkpointer)

# 7. CLI INTERACTION LOOP
def run_chat():
    config = {"configurable": {"thread_id": "stock-chat-1"}}
    
    print("Stock Chatbot with HITL. Type 'quit' to exit.")
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == 'quit':
            break
        
        # Invoke or resume
        result = app.invoke({"messages": [HumanMessage(user_input)]}, config=config)
        
        # Check for interrupt
        while "__interrupt__" in result:
            interrupt_data = result["__interrupt__"][0]
            print(f"\n🤖 {interrupt_data.value['message']}")
            print("Options: yes / no")
            
            decision = input("Your decision: ").strip().lower()
            
            # Resume with decision
            result = app.invoke(Command(resume=decision), config=config)
        
        # Print final response
        last_msg = result["messages"][-1]
        if isinstance(last_msg, AIMessage) and not last_msg.tool_calls:
            print(f"Bot: {last_msg.content}")
        elif isinstance(last_msg, ToolMessage):
            print(f"Bot: {last_msg.content}")

# Run
# run_chat()
```

### 7.2 Key Implementation Details

| Aspect | Basic Example | Advanced Example |
|--------|---------------|------------------|
| **Interrupt Location** | In node function | In custom ToolNode |
| **Decision Type** | Simple string | Structured dict with context |
| **Tool Integration** | Manual | Via ToolNode subclass |
| **Persistence** | MemorySaver | SqliteSaver (persistent) |
| **Frontend** | CLI loop | Streamlit/UI ready |

---

## 8. HITL Patterns Deep Dive

### 8.1 Pattern 1: Action Approval (Before Execution)

```python
# APPROVAL BEFORE RISKY ACTION
def risky_action_node(state):
    # Prepare action details
    action_details = {
        "action": "transfer_funds",
        "from_account": state["from_account"],
        "to_account": state["to_account"],
        "amount": state["amount"]
    }
    
    # INTERRUPT: Ask for approval
    decision = interrupt({
        "type": "approval_required",
        "action": "transfer_funds",
        "details": action_details,
        "risk_level": "high" if state["amount"] > 10000 else "medium",
        "message": f"Approve transfer of ${state['amount']}?"
    })
    
    if decision.get("approved"):
        result = execute_transfer(action_details)
        return {"status": "completed", "result": result}
    else:
        return {"status": "cancelled", "reason": decision.get("reason", "User rejected")}
```

### 8.2 Pattern 2: Output Review (After Generation)

```python
# REVIEW BEFORE FINALIZING
def generate_report(state):
    draft = generate_draft(state["topic"])
    
    # INTERRUPT: Human reviews draft
    decision = interrupt({
        "type": "output_review",
        "draft": draft,
        "message": "Review this report. Approve, request changes, or reject.",
        "options": ["approve", "request_changes", "reject"]
    })
    
    if decision["action"] == "approve":
        return {"final_report": draft, "status": "approved"}
    elif decision["action"] == "request_changes":
        # Loop back with feedback
        return {"draft": draft, "feedback": decision["changes"], "status": "revise"}
    else:
        return {"status": "rejected"}
```

### 8.3 Pattern 3: Ambiguity Clarification

```python
# CLARIFY AMBIGUOUS REQUESTS
def parse_request(state):
    user_query = state["user_query"]
    
    # Detect ambiguity
    if is_ambiguous(user_query):
        clarification = interrupt({
            "type": "clarification",
            "original_query": user_query,
            "ambiguity": detect_ambiguity(user_query),
            "options": generate_options(user_query),
            "message": f"Your request '{user_query}' is ambiguous. What did you mean?"
        })
        return {"clarified_query": clarification["choice"]}
    
    return {"parsed_query": user_query}
```

### 8.4 Pattern 4: Escalation to Human Agent

```python
# ESCALATE TO HUMAN OPERATOR
def escalation_node(state):
    decision = interrupt({
        "type": "escalation",
        "reason": state["escalation_reason"],
        "context": state["conversation_context"],
        "priority": state["priority"],
        "message": "This requires human operator attention. Please provide guidance."
    })
    
    return {
        "human_guidance": decision["guidance"],
        "escalated": True,
        "operator_id": decision.get("operator_id")
    }
```

---

## 9. HITL with Different Frontends

### 9.1 Streamlit Integration

```python
# ============================================
# STREAMLIT HITL INTEGRATION
# ============================================

import streamlit as st
import asyncio

def streamlit_hitl_loop():
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    
    if "hitl_pending" not in st.session_state:
        st.session_state.hitl_pending = False
    
    # User input
    if user_input := st.chat_input("Your message"):
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Run graph
        result = app.invoke({"messages": [HumanMessage(user_input)]}, config=config)
        
        # Handle interrupts
        while "__interrupt__" in result:
            interrupt_data = result["__interrupt__"][0]
            st.session_state.hitl_pending = True
            st.session_state.interrupt_data = interrupt_data
            
            # Render interrupt UI
            render_interrupt_ui(interrupt_data.value)
            st.rerun()
        
        # Normal response
        if not st.session_state.hitl_pending:
            last_msg = result["messages"][-1]
            if isinstance(last_msg, AIMessage) and not last_msg.tool_calls:
                st.session_state.messages.append({"role": "assistant", "content": last_msg.content})

def render_interrupt_ui(interrupt_value):
    st.warning(f"⚠️ **Human Input Required**")
    st.write(interrupt_value.get("message", "Action requires approval"))
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Approve", type="primary"):
            resume_decision = "approve"
    with col2:
        if st.button("❌ Reject"):
            resume_decision = "reject"
    
    if "resume_decision" in locals():
        result = app.invoke(Command(resume=resume_decision), config=config)
        st.session_state.hitl_pending = False
        st.rerun()
```

### 9.2 FastAPI/WebSocket Integration

```python
# ============================================
# FASTAPI HITL ENDPOINT
# ============================================

from fastapi import FastAPI, WebSocket
from pydantic import BaseModel

app = FastAPI()

class ResumeRequest(BaseModel):
    thread_id: str
    decision: dict

@app.websocket("/ws/chat/{thread_id}")
async def chat_websocket(websocket: WebSocket, thread_id: str):
    await websocket.accept()
    config = {"configurable": {"thread_id": thread_id}}
    
    while True:
        data = await websocket.receive_json()
        user_input = data["message"]
        
        result = app.invoke({"messages": [HumanMessage(user_input)]}, config=config)
        
        # Handle interrupts
        while "__interrupt__" in result:
            interrupt_data = result["__interrupt__"][0]
            
            # Send interrupt to frontend
            await websocket.send_json({
                "type": "interrupt",
                "data": interrupt_data.value
            })
            
            # Wait for resume decision
            resume_data = await websocket.receive_json()
            result = app.invoke(Command(resume=resume_data["decision"]), config=config)
        
        # Send final response
        last_msg = result["messages"][-1]
        await websocket.send_json({
            "type": "response",
            "content": last_msg.content
        })
```

---

## 10. HITL + Other LangGraph Features

### 10.1 HITL + Persistence (Required!)

```python
# HITL REQUIRES CHECKPOINTER
# Without checkpointer: interrupt state lost on pause

# Development
checkpointer = MemorySaver()

# Production (SQLite)
from langgraph.checkpoint.sqlite import SqliteSaver
checkpointer = SqliteSaver.from_conn_string("sqlite:///hitl.db")

# Production (PostgreSQL)
from langgraph.checkpoint.postgres import PostgresSaver
checkpointer = PostgresSaver.from_conn_string("postgresql://...")

app = graph.compile(checkpointer=checkpointer)
```

### 10.2 HITL + Streaming

```python
# STREAMING INTERRUPTS
async for update in app.astream(input, config, stream_mode="updates"):
    for node, output in update.items():
        if "__interrupt__" in output:
            # Handle interrupt in streaming mode
            interrupt_data = output["__interrupt__"][0]
            # ... handle interrupt
        else:
            # Normal streaming output
            yield output
```

### 10.3 HITL + Subgraphs

```python
# HITL IN SUBGRAPHS
# Subgraph can have its own interrupts

def subgraph_with_hitl(state):
    subgraph = StateGraph(SubState)
    subgraph.add_node("process", process_node)
    subgraph.add_node("approve", approval_node)  # Has interrupt
    subgraph.add_edge(START, "process")
    subgraph.add_edge("process", "approve")
    subgraph.add_edge("approve", END)
    
    return subgraph.compile(checkpointer=checkpointer)

# Parent graph calls subgraph
parent_graph.add_node("subgraph", subgraph_with_hitl)
```

---

## 11. Testing HITL Workflows

```python
# ============================================
# TESTING HITL WORKFLOWS
# ============================================

import pytest
from langgraph.types import Command

def test_hitl_approval_flow():
    """Test complete HITL approval flow."""
    config = {"configurable": {"thread_id": "test-1"}}
    
    # Step 1: Invoke - should pause at interrupt
    result = app.invoke({"action": "delete_files", "files": ["test.txt"]}, config=config)
    
    # Verify interrupt occurred
    assert "__interrupt__" in result
    interrupt_data = result["__interrupt__"][0]
    assert interrupt_data.value["type"] == "approval"
    
    # Step 2: Resume with approval
    result = app.invoke(Command(resume={"approved": True}), config=config)
    
    # Verify completion
    assert "__interrupt__" not in result
    assert result["status"] == "completed"

def test_hitl_rejection_flow():
    """Test HITL rejection flow."""
    config = {"configurable": {"thread_id": "test-2"}}
    
    result = app.invoke({"action": "delete_files"}, config=config)
    assert "__interrupt__" in result
    
    # Resume with rejection
    result = app.invoke(Command(resume={"approved": False, "reason": "Not authorized"}), config=config)
    
    assert result["status"] == "cancelled"

def test_hitl_multiple_interrupts():
    """Test multiple interrupts in one flow."""
    config = {"configurable": {"thread_id": "test-3"}}
    
    # First interrupt
    result = app.invoke({"step": 1}, config=config)
    assert "__interrupt__" in result
    result = app.invoke(Command(resume="continue"), config=config)
    
    # Second interrupt
    result = app.invoke({"step": 2}, config=config)
    assert "__interrupt__" in result
    result = app.invoke(Command(resume="continue"), config=config)
    
    # Completion
    assert "__interrupt__" not in result
```

---

## 12. Common Pitfalls & Solutions

| Pitfall | Cause | Solution |
|---------|-------|----------|
| **Interrupt not working** | No checkpointer | Add `checkpointer=MemorySaver()` or persistent checkpointer |
| **State lost on resume** | Not using same `thread_id` | Use same `config={"configurable": {"thread_id": "same-id"}}` |
| **Interrupt fires repeatedly** | Not handling resume correctly | Ensure `Command(resume=...)` matches interrupt payload |
| **State not updated after resume** | Not returning updated state from node | Node after interrupt must return state updates |
| **Multiple interrupts confusing** | No interrupt ID tracking | Add unique `interrupt_id` to payload |
| **Frontend not receiving interrupt** | Wrong stream mode | Use `stream_mode="updates"` to catch interrupts |

---

## 13. Quick Reference: HITL Cheat Sheet

```python
# ============================================
# HITL QUICK REFERENCE
# ============================================

# 1. BASIC INTERRUPT
from langgraph.types import interrupt, Command

def my_node(state):
    decision = interrupt({
        "question": "Approve?",
        "options": ["yes", "no"]
    })
    return {"decision": decision}

# 2. RESUME
result = app.invoke(Command(resume={"choice": "yes"}), config)

# 3. CHECKPOINTER REQUIRED
from langgraph.checkpoint.memory import MemorySaver
app = graph.compile(checkpointer=MemorySaver())

# 4. CONFIG WITH THREAD_ID
config = {"configurable": {"thread_id": "user-123"}}

# 4. INVOKE → INTERRUPT → RESUME
result = app.invoke(input, config=config)
if "__interrupt__" in result:
    decision = get_human_decision(result["__interrupt__"][0])
    result = app.invoke(Command(resume=decision), config=config)

# 5. CUSTOM TOOL NODE WITH HITL
class HITLToolNode(ToolNode):
    async def ainvoke(self, state, config=None):
        # Check for specific tool calls
        # Call interrupt() for approval
        pass

# 6. STREAMLIT INTERRUPT HANDLING
if "__interrupt__" in result:
    render_approval_ui(result["__interrupt__"][0].value)
    if st.button("Approve"):
        result = app.invoke(Command(resume="yes"), config=config)

# 6. FASTAPI RESUME ENDPOINT
@app.post("/resume/{thread_id}")
async def resume(thread_id: str, decision: dict):
    config = {"configurable": {"thread_id": thread_id}}
    return app.invoke(Command(resume=decision), config=config)
```

---

## 14. Key Takeaways

| Concept | Essence |
|---------|---------|
| **HITL Definition** | Human checkpoints at critical AI decision points |
| **Two Core Reasons** | 1) LLM imperfections (accuracy) 2) Accountability (liability) |
| **Key Benefits** | Accuracy, Safety, Ethical Alignment, Trust, Compliance |
| **Common Patterns** | Approval, Review, Clarification, Escalation |
| **LangGraph Primitives** | `interrupt()`, `Command(resume=...)`, Checkpointer |
| **Requirements** | Checkpointer (persistence) + `thread_id` in config |
| **Flow** | Execute → Interrupt (pause) → Human decides → Resume → Continue |
| **Integration** | Works with tools, streaming, subgraphs, any frontend |

---

## 15. Resources & References

### Videos
- **(HITL):** https://youtu.be/xxqZzVZ4gE0 

### Official Documentation
- **HITL Guide:** https://docs.langchain.com/oss/python/langgraph/interrupts
- **Checkpointers:** https://docs.langchain.com/oss/python/langgraph/checkpointers
- **Command API:** https://docs.langchain.com/oss/python/langgraph/api-reference#command
- **Persistence:** https://docs.langchain.com/oss/python/langgraph/persistence
