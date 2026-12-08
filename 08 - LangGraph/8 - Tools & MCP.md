# LangGraph Lecture 8: Tools & MCP Client

## 1. Overview: From Hardcoded Tools to Standardized MCP

```
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                    TOOL INTEGRATION EVOLUTION                                            │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                          │
│  PHASE 1: HARDCODED TOOLS                               PHASE 2: MCP                     │
│  ─────────────────────────────                          ──────────────────────           │
│                                                                                          │
│  • Calculator tool (Python function)                    • MCP = Model Context Protocol   │
│  • DuckDuckGo search (LangChain tool)                   • Standardized tool interface    │
│  • Stock price tool (API wrapper)                       • Server-client separation       │
│  • All tools defined IN client code                     • Tools live on SERVER           │
│  • Tight coupling                                       • Client = lightweight config    │
│  • Brittle: API changes break client                    • API changes = server-side only │
│  • Manual tool registration                             • Auto-discovery of tools        │
│                                                                                          │
│  PROBLEM:                                                      SOLUTION:                 │
│  ──────────                                                  ──────────                  │
│  GitHub API v1 → v2: Update client code              Server updates, client unchanged    │
│  Add new tool: Modify client                        Server adds, client auto-discovers   │
│  Multiple APIs: Each needs wrapper                  Unified MCP interface                │
│  Version conflicts: Dependency hell                 Isolated tool servers                │
│                                                                                          │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## PART A: TOOLS IN LANGGRAPH

---

## 2. Tool Integration Fundamentals

### 2.1 Why Tools?

> **Tools** give LLMs the ability to **perform actions** beyond text generation: calculations, API calls, database queries, file operations, etc.

```
CHATBOT WITHOUT TOOLS:          CHATBOT WITH TOOLS:
─────────────────────          ──────────────────
User: "What's 15% of 2450?"    User: "What's 15% of 2450?"
Bot: "I cannot calculate."     Bot: [calls calculator(2450*0.15)]
                               Bot: "15% of 2450 = 367.5"

User: "Latest AI news?"        User: "Latest AI news?"
Bot: "My training cutoff..."   Bot: [calls web_search("AI news 2025")]
                               Bot: "Here are today's top stories..."
```

### 2.2 Tool Types in LangGraph

| Tool Type | Source | Example |
|-----------|--------|---------|
| **Built-in LangChain** | `langchain_community.tools` | DuckDuckGoSearch, Wikipedia, ArXiv |
| **Custom Python Function** | `@tool` decorator | Calculator, custom math |
| **API Wrapper** | Custom class + `@tool` | Stock price, weather, GitHub |
| **MCP Server Tools** | External MCP server | Any standardized tool |

---

## 3. Building Tools: Complete Implementation

### 3.1 Tool 1: Calculator (Pure Python)

```python
# ============================================
# TOOL 1: CALCULATOR (Custom Python Function)
# ============================================

from langchain_core.tools import tool
import math

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression.
    Supports: +, -, *, /, **, %, sqrt(), sin(), cos(), log(), pi, e
    Example: "2 * (3 + 4) ** 2" or "sqrt(144) + sin(pi/2)"
    """
    try:
        # Safe evaluation with math functions
        allowed_names = {
            k: v for k, v in math.__dict__.items() if not k.startswith("_")
        }
        allowed_names.update({"abs": abs, "round": round, "min": min, "max": max})
        
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

# Test
print(calculator.invoke({"expression": "2 * (3 + 4) ** 2"}))
# Result: 98
```

### 3.2 Tool 2: Internet Search (LangChain Built-in)

```python
# ============================================
# TOOL 2: DUCKDUCKGO SEARCH (LangChain Built-in)
# ============================================

from langchain_community.tools import DuckDuckGoSearchRun

# Option 1: Direct usage
search_tool = DuckDuckGoSearchRun()

# Option 2: With custom parameters
from langchain_community.tools import DuckDuckGoSearchResults

search_tool = DuckDuckGoSearchResults(
    num_results=5,
    output_format="list"  # Returns list of dicts
)

# Test
results = search_tool.invoke("Latest AI news 2025")
# Returns: [{"title": "...", "link": "...", "snippet": "..."}, ...]
```

### 3.3 Tool 3: Stock Price (API Wrapper)

```python
# ============================================
# TOOL 3: STOCK PRICE (External API Wrapper)
# ============================================

from langchain_core.tools import tool
import yfinance as yf
import json

@tool
def get_stock_price(symbol: str) -> str:
    """
    Get current stock price for a given symbol.
    Example: "AAPL", "GOOGL", "TSLA", "MSFT"
    """
    try:
        ticker = yf.Ticker(symbol.upper())
        info = ticker.info
        
        current_price = info.get("currentPrice") or info.get("regularMarketPrice")
        previous_close = info.get("previousClose")
        change = current_price - previous_close if current_price and previous_close else 0
        change_pct = (change / previous_close * 100) if previous_close else 0
        
        return json.dumps({
            "symbol": symbol.upper(),
            "price": current_price,
            "change": change,
            "change_percent": round(change_pct, 2),
            "currency": info.get("currency", "USD"),
            "market_state": info.get("marketState", "UNKNOWN")
        })
    except Exception as e:
        return json.dumps({"error": f"Failed to fetch {symbol}: {str(e)}"})

# Test
print(get_stock_price.invoke({"symbol": "AAPL"}))
# {"symbol": "AAPL", "price": 175.43, "change": 2.1, "change_percent": 1.21, ...}
```

---

## 4. Integrating Tools into LangGraph Chatbot

### 4.1 State with Tool Messages

```python
# ============================================
# STATE WITH TOOL SUPPORT
# ============================================

from typing import TypedDict, Annotated
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage, ToolMessage

class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    # Tool messages are automatically handled by add_messages reducer
```

### 4.2 Tool Binding to LLM

```python
# ============================================
# BIND TOOLS TO LLM
# ============================================

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# Collect all tools
tools = [calculator, search_tool, get_stock_price]

# Bind to LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# The LLM now knows about these tools and can call them
```

### 4.3 Chatbot Node with Tool Execution

```python
# ============================================
# CHATBOT NODE: LLM + TOOL EXECUTION
# ============================================

from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage

# Method 1: Manual tool execution
def chatbot_node(state: ChatState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# Method 2: Use ToolNode (handles parallel tool calls)
tool_node = ToolNode(tools)

def chatbot_node(state: ChatState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: ChatState):
    """Route to tools if LLM made tool calls"""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return END

# GRAPH
graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", should_continue, {
    "tools": "tools",
    END: END
})
graph.add_edge("tools", "chatbot")  # Loop back after tool execution
```

### 4.4 Complete Working Chatbot with Tools

```python
# ============================================
# COMPLETE TOOL-ENABLED CHATBOT 
# ============================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, Annotated
from langgraph.graph import add_messages
import yfinance as yf
import json

# 1. TOOLS
@tool
def calculator(expression: str) -> str:
    """Evaluate mathematical expressions."""
    try:
        allowed = {k: v for k, v in __import__('math').__dict__.items() if not k.startswith("_")}
        allowed.update({"abs": abs, "round": round})
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"

search_tool = DuckDuckGoSearchRun()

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

tools = [calculator, search_tool, get_stock_price]

# 2. LLM WITH TOOLS
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# 3. STATE
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]

# 4. NODES
def chatbot(state: ChatState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

tool_node = ToolNode(tools)

def should_continue(state: ChatState):
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END

# 5. GRAPH
graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", tool_node)
graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "chatbot")

# 6. COMPILE WITH PERSISTENCE
checkpointer = SqliteSaver.from_conn_string("sqlite:///chatbot_tools.db")
app = graph.compile(checkpointer=checkpointer)

# 7. TEST
config = {"configurable": {"thread_id": "tools-demo-1"}}

test_inputs = [
    "Hello!",
    "What's 15% of 2450?",
    "Search for latest AI news",
    "What's AAPL stock price?",
    "Calculate sqrt(144) + sin(pi/2)"
]

for user_input in test_inputs:
    print(f"\nUser: {user_input}")
    result = app.invoke({"messages": [HumanMessage(user_input)]}, config=config)
    print(f"Bot: {result['messages'][-1].content[:200]}...")
```

---

## 5. Streaming Tool-Enabled Chatbot

```python
# ============================================
# STREAMING WITH TOOLS
# ============================================

# Stream with "messages" mode shows LLM tokens
# Stream with "updates" mode shows tool execution events

async def stream_chat(user_input, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    
    async for update in app.astream(
        {"messages": [HumanMessage(user_input)]},
        config=config,
        stream_mode="updates"
    ):
        for node, output in update.items():
            if node == "chatbot":
                # LLM response (may include tool calls)
                msg = output["messages"][-1]
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"🔧 Calling {tc['name']}({tc['args']})")
                else:
                    print(msg.content, end="", flush=True)
            elif node == "tools":
                # Tool results
                for tm in output["messages"]:
                    print(f"\n📋 Tool result: {tm.content[:100]}...")

# Usage
await stream_chat("Calculate 25 * 47 and search for Python tutorials", "stream-1")
```

---

## PART B: MCP CLIENT IN LANGGRAPH

---

## 6. MCP Fundamentals

### 6.1 What is MCP?

> **MCP (Model Context Protocol)** is a standardized protocol for connecting LLMs to external tools and data sources. It separates **tool logic (Server)** from **LLM integration (Client)**.

```
MCP ARCHITECTURE:
─────────────────────────────────────────────────────────────────────────────
┌─────────────────────┐         MCP Protocol (JSON-RPC)         ┌─────────────────────┐
│                     │  ◄────────────────────────────────────▶ │                     │
│   MCP CLIENT        │                                         │   MCP SERVER        │
│   (LangGraph App)   │                                         │   (Tool Logic)      │
│                     │                                         │                     │
│  • Lightweight      │  1. List available tools                │  • Tool definitions │
│  • Tool discovery   │  2. Call tool with args                 │  • Tool execution   │
│  • LLM integration  │  3. Receive results                     │  • Business logic   │
│  • Config only      │                                         │  • API integrations │
│                     │                                         │                     │
└─────────────────────┘                                         └─────────────────────┘

KEY INSIGHT: Tool logic lives on SERVER. Client only needs config!
```

### 6.2 Why MCP? The Brittleness Problem

```
TRADITIONAL TOOL INTEGRATION (Brittle):
─────────────────────────────────────────────────────────────────────────────
GitHub API v1 → v2:
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. GitHub changes API                                                   │
│ 2. Your wrapper code breaks                                             │
│ 3. You must:                                                            │
│    - Read new docs                                                      │
│    - Update function signatures                                         │
│    - Handle new response formats                                        │
│    - Test thoroughly                                                    │
│    - Deploy new client version                                          │
│ 4. Meanwhile: Your chatbot is broken! 💥                                │
└─────────────────────────────────────────────────────────────────────────┘

MCP APPROACH (Resilient):
─────────────────────────────────────────────────────────────────────────────
GitHub API v1 → v2:
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. GitHub changes API                                                   │
│ 2. MCP SERVER updates (maintained by GitHub or community)               │
│ 3. Your CLIENT: Zero changes needed! ✅                                 │
│ 4. Tools auto-discovered on next connection                             │
│ 5. Chatbot continues working seamlessly                                 │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Building MCP Client in LangGraph

### 7.1 Prerequisites: Async-First Architecture

```python
# ============================================
# MCP REQUIRES ASYNC (Critical!)
# ============================================

# MCP Python SDK is async-only
# LangGraph supports both sync and async
# Streamlit is fundamentally sync → needs adaptation
# SQLite is sync → use aiosqlite

# INSTALL
# pip install mcp langgraph-mcp aiosqlite

# KEY CHANGES FOR ASYNC:
# ─────────────────────────────────────────────────────────────────────────────
# 1. All nodes become async def
# 2. Use ainvoke/astream instead of invoke/stream
# 3. Database: sqlite3 → aiosqlite
# 4. Streamlit: run async via asyncio.run() or use async-compatible UI
```

### 7.2 MCP Client Setup

```python
# ============================================
# MCP CLIENT INITIALIZATION
# ============================================

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langgraph_mcp import MCPClient  # Or custom implementation

# Local server (stdio transport)
math_server_params = StdioServerParameters(
    command="python",
    args=["-m", "mcp_server_math"],  # Local math MCP server
    env=None
)

# Remote server (HTTP/SSE transport)
github_server_params = StdioServerParameters(
    command="npx",
    args=["-y", "@modelcontextprotocol/server-github"],
    env={"GITHUB_TOKEN": "your_token"}
)

# Create client sessions
async def create_mcp_sessions():
    # Math server
    math_read, math_write = await stdio_client(math_server_params).__aenter__()
    math_session = ClientSession(math_read, math_write)
    await math_session.initialize()
    
    # GitHub server
    github_read, github_write = await stdio_client(github_server_params).__aenter__()
    github_session = ClientSession(github_read, github_write)
    await github_session.initialize()
    
    return math_session, github_session
```

### 7.3 Fetching Tools from MCP Servers

```python
# ============================================
# FETCH & MERGE TOOLS FROM MULTIPLE MCP SERVERS
# ============================================

from langchain_core.tools import BaseTool
from langchain_mcp import convert_mcp_tool  # Or custom conversion

async def fetch_all_mcp_tools(sessions: dict) -> list[BaseTool]:
    """Fetch tools from all MCP servers and convert to LangChain tools."""
    all_tools = []
    
    for server_name, session in sessions.items():
        # List available tools
        tools_result = await session.list_tools()
        
        for mcp_tool in tools_result.tools:
            # Convert MCP tool to LangChain tool
            lc_tool = convert_mcp_tool(mcp_tool, session, server_name)
            all_tools.append(lc_tool)
            print(f"Loaded: {server_name}.{mcp_tool.name}")
    
    return all_tools

# Usage
sessions = {"math": math_session, "github": github_session}
mcp_tools = await fetch_all_mcp_tools(sessions)
# Now mcp_tools contains tools from BOTH servers!

# Bind to LLM
llm_with_mcp_tools = llm.bind_tools(mcp_tools)
```

### 7.4 Complete MCP Client Implementation

```python
# ============================================
# COMPLETE MCP CLIENT IN LANGGRAPH
# ============================================

import asyncio
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import BaseTool
from typing import TypedDict, Annotated
from langgraph.graph import add_messages
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp import convert_mcp_tool

# 1. STATE (Async-compatible)
class MCPChatState(TypedDict):
    messages: Annotated[list, add_messages]

# 2. MCP SERVER CONFIGURATIONS
MCP_SERVERS = {
    "math": StdioServerParameters(
        command="python",
        args=["-m", "mcp_server_math"],
    ),
    "expense_tracker": StdioServerParameters(
        command="python",
        args=["-m", "mcp_server_expense_tracker"],
    ),
    "github": StdioServerParameters(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-github"],
        env={"GITHUB_TOKEN": "your_github_token"}
    )
}

# 3. GLOBAL SESSIONS (initialized at startup)
mcp_sessions: dict[str, ClientSession] = {}
mcp_tools: list[BaseTool] = []

async def initialize_mcp():
    """Initialize all MCP connections and fetch tools."""
    global mcp_sessions, mcp_tools
    
    for name, params in MCP_SERVERS.items():
        read, write = await stdio_client(params).__aenter__()
        session = ClientSession(read, write)
        await session.initialize()
        mcp_sessions[name] = session
        
        # Fetch tools
        tools_result = await session.list_tools()
        for mcp_tool in tools_result.tools:
            lc_tool = convert_mcp_tool(mcp_tool, session, name)
            mcp_tools.append(lc_tool)
            print(f"✅ Loaded: {name}.{mcp_tool.name}")

# 4. LLM WITH MCP TOOLS
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
# Tools will be bound after initialization

# 5. NODES
async def chatbot_node(state: MCPChatState):
    global llm_with_tools
    if not hasattr(chatbot_node, "bound_llm"):
        chatbot_node.bound_llm = llm.bind_tools(mcp_tools)
    
    response = await chatbot_node.bound_llm.ainvoke(state["messages"])
    return {"messages": [response]}

async def should_continue(state: MCPChatState):
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END

# ToolNode works with MCP tools (they're standard LangChain tools)
tool_node = ToolNode(mcp_tools)

# 6. GRAPH
graph = StateGraph(MCPChatState)
graph.add_node("chatbot", chatbot_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", should_continue, {
    "tools": "tools",
    END: END
})
graph.add_edge("tools", "chatbot")

# 7. COMPILE WITH ASYNC CHECKPOINTER
# Use aiosqlite for async persistence
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

async def main():
    # Initialize MCP
    await initialize_mcp()
    
    # Create checkpointer
    checkpointer = AsyncSqliteSaver.from_conn_string("sqlite+aiosqlite:///mcp_chatbot.db")
    
    # Compile
    app = graph.compile(checkpointer=checkpointer)
    
    # Test
    config = {"configurable": {"thread_id": "mcp-demo-1"}}
    
    test_inputs = [
        "Calculate 25 * 47 using the math tool",
        "Add expense: $50 for lunch",
        "List my expenses",
        "Search GitHub for langchain-ai/langgraph repo"
    ]
    
    for user_input in test_inputs:
        print(f"\n👤 User: {user_input}")
        async for update in app.astream(
            {"messages": [HumanMessage(user_input)]},
            config=config,
            stream_mode="updates"
        ):
            for node, output in update.items():
                if node == "chatbot":
                    msg = output["messages"][-1]
                    if msg.tool_calls:
                        for tc in msg.tool_calls:
                            print(f"  🔧 {tc['name']}({tc['args']})")
                    else:
                        print(f"  🤖 {msg.content[:100]}...")
                elif node == "tools":
                    for tm in output["messages"]:
                        print(f"  📋 Result: {tm.content[:100]}...")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 8. MCP Server Examples

### 8.1 Local Math MCP Server

```python
# mcp_server_math.py
# ============================================
# SIMPLE MCP SERVER: MATH OPERATIONS
# ============================================

from mcp.server import Server
from mcp.types import Tool, TextContent
import math

server = Server("math-server")

@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="calculate",
            description="Evaluate a mathematical expression",
            inputSchema={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression"}
                },
                "required": ["expression"]
            }
        ),
        Tool(
            name="sqrt",
            description="Calculate square root",
            inputSchema={
                "type": "object",
                "properties": {
                    "number": {"type": "number", "description": "Number to sqrt"}
                },
                "required": ["number"]
            }
        ),
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "calculate":
        expr = arguments["expression"]
        allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        result = eval(expr, {"__builtins__": {}}, allowed)
        return [TextContent(type="text", text=str(result))]
    
    elif name == "sqrt":
        num = arguments["number"]
        result = math.sqrt(num)
        return [TextContent(type="text", text=str(result))]
    
    raise ValueError(f"Unknown tool: {name}")

if __name__ == "__main__":
    import sys
    from mcp.server.stdio import stdio_server
    
    async def run():
        async with stdio_server() as (read, write):
            await server.run(read, write)
    
    asyncio.run(run())
```

### 8.2 Remote Expense Tracker MCP Server

```python
# mcp_server_expense_tracker.py
# ============================================
# MCP SERVER: EXPENSE TRACKING (Persistent)
# ============================================

from mcp.server import Server
from mcp.types import Tool, TextContent
import aiosqlite
import json
from datetime import datetime

server = Server("expense-tracker")
DB_PATH = "expenses.db"

async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY,
                amount REAL,
                category TEXT,
                description TEXT,
                date TEXT
            )
        """)
        await db.commit()

@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(name="add_expense", description="Add a new expense",
            inputSchema={"type": "object", "properties": {
                "amount": {"type": "number"},
                "category": {"type": "string"},
                "description": {"type": "string"}
            }, "required": ["amount", "category"]}),
        Tool(name="list_expenses", description="List all expenses",
            inputSchema={"type": "object", "properties": {}}),
        Tool(name="summarize_expenses", description="Get expense summary",
            inputSchema={"type": "object", "properties": {}}),
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    async with aiosqlite.connect(DB_PATH) as db:
        if name == "add_expense":
            await db.execute(
                "INSERT INTO expenses (amount, category, description, date) VALUES (?, ?, ?, ?)",
                (arguments["amount"], arguments["category"], 
                 arguments.get("description", ""), datetime.now().isoformat())
            )
            await db.commit()
            return [TextContent(type="text", text="Expense added successfully")]
        
        elif name == "list_expenses":
            cursor = await db.execute("SELECT * FROM expenses ORDER BY date DESC")
            rows = await cursor.fetchall()
            return [TextContent(type="text", text=json.dumps([
                {"id": r[0], "amount": r[1], "category": r[2], 
                 "description": r[3], "date": r[4]} for r in rows
            ]))]
        
        elif name == "summarize_expenses":
            cursor = await db.execute("""
                SELECT category, SUM(amount) as total 
                FROM expenses GROUP BY category
            """)
            rows = await cursor.fetchall()
            return [TextContent(type="text", text=json.dumps({
                r[0]: r[1] for r in rows
            }))]
    
    raise ValueError(f"Unknown tool: {name}")

if __name__ == "__main__":
    asyncio.run(init_db())
    from mcp.server.stdio import stdio_server
    
    async def run():
        async with stdio_server() as (read, write):
            await server.run(read, write)
    
    asyncio.run(run())
```

---

## 9. Key Code Changes for MCP Integration

```python
# ============================================
# KEY CHANGES FOR MCP INTEGRATION
# ============================================

CHANGES = {
    "1. Async Conversion": {
        "before": "def chatbot(state): return llm.invoke(...)",
        "after": "async def chatbot(state): return await llm.ainvoke(...)",
        "reason": "MCP SDK is async-only"
    },
    
    "2. Database": {
        "before": "import sqlite3",
        "after": "import aiosqlite",
        "reason": "SQLite is sync; MCP needs async throughout"
    },
    
    "3. Streamlit/UI": {
        "before": "st.write_stream(sync_generator)",
        "after": "async def stream(): async for chunk in astream(): yield chunk",
        "reason": "Streamlit is fundamentally sync; need async wrapper"
    },
    
    "4. Tool Loading": {
        "before": "tools = [calculator, search, stock]",
        "after": "mcp_tools = await fetch_all_mcp_tools(sessions)",
        "reason": "Tools discovered from MCP servers at runtime"
    },
    
    "5. Checkpointer": {
        "before": "SqliteSaver.from_conn_string('sqlite:///db')",
        "after": "AsyncSqliteSaver.from_conn_string('sqlite+aiosqlite:///db')",
        "reason": "Async checkpointer for async graph"
    }
}
```

---

## 10. Complete Architecture: MCP-Enabled Chatbot

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MCP-ENABLED CHATBOT ARCHITECTURE                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  USER INTERFACE (Streamlit/Async)                                           │
│        │                                                                    │
│        ▼                                                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                    LANGGRAPH GRAPH (Async)                          │    │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐              │    │
│  │  │  CHATBOT    │───▶│   TOOLS     │───▶│  CHATBOT    │  (loop)      │    │
│  │  │  NODE       │    │   NODE      │    │  NODE       │              │    │
│  │  └──────┬──────┘    └──────┬──────┘    └─────────────┘              │    │
│  │         │                  │                                        │    │
│  │         ▼                  ▼                                        │    │
│  │  ┌─────────────────────────────────────────────────────────────┐    │    │
│  │  │              MCP TOOLS (LangChain compatible)               │    │    │
│  │  │  ┌───────────┐  ┌──────────────┐  ┌──────────────────────┐  │    │    │
│  │  │  │ Calculator│  │ Web Search   │  │ Stock Price (local)  │  │    │    │
│  │  │  └───────────┘  └──────────────┘  └──────────────────────┘  │    │    │
│  │  │  ┌───────────┐  ┌──────────────┐  ┌──────────────────────┐  │    │    │
│  │  │  │ Math MCP  │  │ GitHub MCP   │  │ Expense MCP (remote) │  │    │    │
│  │  │  │ (local)   │  │ (remote)     │  │ (remote)             │  │    │    │
│  │  │  └───────────┘  └──────────────┘  └──────────────────────┘  │    │    │
│  │  └─────────────────────────────────────────────────────────────┘    │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│        │                    │                    │                          │
│        ▼                    ▼                    ▼                          │
│  ┌─────────────┐    ┌──────────────────┐    ┌──────────────────────┐        │
│  │   LOCAL     │    │   REMOTE MCP     │    │   REMOTE MCP         │        │
│  │   TOOLS     │    │   SERVERS        │    │   SERVERS            │        │
│  │  (in-proc)  │    │  • GitHub        │    │  • Expense Tracker   │        │
│  │             │    │  • Custom APIs   │    │  • Database MCP      │        │
│  └─────────────┘    └──────────────────┘    └──────────────────────┘        │
│                                                                             │
│  PERSISTENCE: AsyncSqliteSaver (aiosqlite)                                  │
│  STREAMING: astream(stream_mode="messages/updates")                         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 11. Testing MCP Tools

```python
# ============================================
# TESTING MCP INTEGRATION
# ============================================

async def test_mcp_chatbot():
    await initialize_mcp()
    
    config = {"configurable": {"thread_id": "mcp-test-1"}}
    
    test_cases = [
        # Math MCP
        ("Calculate 15% of 2450", "math.calculate"),
        ("Square root of 144", "math.sqrt"),
        
        # Expense Tracker MCP
        ("Add expense: $25.50 for coffee, category: food", "expense_tracker.add_expense"),
        ("List my expenses", "expense_tracker.list_expenses"),
        ("Summarize expenses by category", "expense_tracker.summarize_expenses"),
        
        # GitHub MCP (if configured)
        ("Search for langchain-ai/langgraph repo", "github.search_repositories"),
    ]
    
    for user_input, expected_tool in test_cases:
        print(f"\n🧪 Test: {user_input}")
        print(f"   Expected tool: {expected_tool}")
        
        async for update in app.astream(
            {"messages": [HumanMessage(user_input)]},
            config=config,
            stream_mode="updates"
        ):
            for node, output in update.items():
                if node == "chatbot":
                    msg = output["messages"][-1]
                    if msg.tool_calls:
                        for tc in msg.tool_calls:
                            print(f"   ✅ Called: {tc['name']}")
                            assert tc['name'] == expected_tool
                elif node == "tools":
                    for tm in output["messages"]:
                        print(f"   📋 Result: {tm.content[:80]}...")

# Run
# asyncio.run(test_mcp_chatbot())
```

---

## 12. Quick Reference: Tools & MCP Cheat Sheet

```python
# ============================================
# TOOLS QUICK REFERENCE
# ============================================

# 1. CUSTOM TOOL (Decorator)
from langchain_core.tools import tool

@tool
def my_tool(param: str) -> str:
    """Description for LLM."""
    return f"Result: {param}"

# 2. LANGCHAIN BUILT-IN
from langchain_community.tools import DuckDuckGoSearchRun
search = DuckDuckGoSearchRun()

# 3. BIND TO LLM
llm_with_tools = llm.bind_tools([tool1, tool2, tool3])

# 4. TOOL NODE (Auto-executes tool calls)
from langgraph.prebuilt import ToolNode
tool_node = ToolNode([tool1, tool2, tool3])

# 5. ROUTING
def should_continue(state):
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END

# ============================================
# MCP QUICK REFERENCE
# ============================================

# 1. SERVER PARAMETERS
from mcp import StdioServerParameters

params = StdioServerParameters(
    command="python",
    args=["-m", "my_mcp_server"],
    env={"API_KEY": "secret"}
)

# 2. CLIENT SESSION
from mcp.client.stdio import stdio_client
from mcp import ClientSession

read, write = await stdio_client(params).__aenter__()
session = ClientSession(read, write)
await session.initialize()

# 3. LIST TOOLS
tools_result = await session.list_tools()

# 4. CALL TOOL
result = await session.call_tool("tool_name", {"arg": "value"})

# 5. CONVERT TO LANGCHAIN
from langchain_mcp import convert_mcp_tool
lc_tool = convert_mcp_tool(mcp_tool, session, "server_name")

# 6. ASYNC GRAPH
app = graph.compile(checkpointer=AsyncSqliteSaver("sqlite+aiosqlite:///db"))
result = await app.ainvoke(input, config)

# 7. STREAMING
async for update in app.astream(input, config, stream_mode="updates"):
    for node, out in update.items():
        if node == "chatbot" and out["messages"][-1].tool_calls:
            print(f"Tool call: {out['messages'][-1].tool_calls}")
```

---

## 13. Common Pitfalls & Solutions

### 13.1 Tools Pitfalls

| Pitfall | Solution |
|---------|----------|
| **LLM doesn't call tool** | Improve tool description; add examples in system prompt |
| **Tool call fails silently** | Wrap tool in try/except; return error as string |
| **Parallel tool calls fail** | Use `ToolNode` (handles parallel automatically) |
| **Tool returns wrong type** | Ensure tool returns `str`; LLM expects string |
| **State not updated after tool** | ToolNode auto-merges; check `add_messages` reducer |

### 13.2 MCP Pitfalls

| Pitfall | Solution |
|---------|----------|
| **Sync/async mismatch** | Make ALL nodes async; use `ainvoke`/`astream` |
| **Server not starting** | Check command/args; test server standalone first |
| **Tools not discovered** | Call `session.initialize()` before `list_tools()` |
| **Connection drops** | Implement reconnection logic; health checks |
| **Streamlit blocking** | Run async via `asyncio.run()` or use separate thread |
| **Database locked** | Use `aiosqlite` with proper connection pooling |

---

## 14. Key Takeaways

### Tools in LangGraph
| Concept | Essence |
|---------|---------|
| **Tool Types** | Custom (`@tool`), Built-in (LangChain), API wrappers, MCP |
| **Binding** | `llm.bind_tools([tools])` makes LLM aware of tools |
| **Execution** | `ToolNode` auto-executes tool calls from LLM |
| **Routing** | Conditional edge checks `message.tool_calls` |
| **Loop** | Tools → Chatbot → (more tools?) → Chatbot... |

### MCP (Model Context Protocol)
| Concept | Essence |
|---------|---------|
| **Philosophy** | Separation of concerns: Server = tool logic, Client = config |
| **Protocol** | JSON-RPC over stdio (local) or HTTP/SSE (remote) |
| **Discovery** | `session.list_tools()` → auto-convert to LangChain tools |
| **Resilience** | Server updates don't break client |
| **Async Required** | MCP SDK is async-only; full stack must be async |

### Production Pattern
| Concept | Essence |
|---------|---------|
| **Async Stack** | LangGraph + aiosqlite + async MCP + async LLM |
| **Persistence** | `AsyncSqliteSaver` for checkpointing |
| **Streaming** | `astream(stream_mode="updates")` for tool visibility |
| **Mixed Tools** | Local tools + MCP tools merged seamlessly |

---

## 15. Resources & References

### Official Documentation
- **LangGraph Tools:** https://docs.langchain.com/oss/python/langgraph/how-to/tools
- **MCP Python SDK:** https://github.com/modelcontextprotocol/python-sdk
- **MCP Spec:** https://modelcontextprotocol.io/
- **LangGraph MCP:** https://docs.langchain.com/oss/python/langgraph/mcp
