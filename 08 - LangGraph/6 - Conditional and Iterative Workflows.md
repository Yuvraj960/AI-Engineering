# LangGraph Lecture 6: Conditional & Iterative Workflows

## 1. Overview: The Decision & Loop Constructs

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    WORKFLOW CONTROL STRUCTURES                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  CONDITIONAL (If/Else/Switch)          ITERATIVE (Loops)                    │
│  ─────────────────────────────         ─────────────────                    │
│                                                                             │
│  One-of-N branches                     Repeat until condition               │
│  ┌──────────┐                            ┌──────────────────┐               │
│  │ Condition│──→ Path A                  │  ┌────────────┐  │               │
│  └──────────┘   │ Path B                 │  │  Process   │──┘               │
│       │         │ Path C                 │  └──────┬─────┘                  │
│       ▼         │ Path D                 │         │                        │
│   Execute       └──────────────          │   Check Condition                │
│   ONE path                               │         │                        │
│                                          │    ┌────┴────┐                   │
│  Like: if/elif/else                      │    ▼         ▼                   │
│  Or: switch/case                         │  Yes         No                  │
│                                          │   │          │                   │
│  KEY: Mutual exclusion                   │   ▼          └── Continue/Exit   │
│       Only ONE branch executes           │  Refine                          │
│                                          │   │                              │
│                                          └───┘                              │
│                                            KEY: Repetition                  │
│                                            Until quality/success            │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

> **Key Insight:** Conditional = **branching** (choose one path). Iterative = **looping** (repeat with refinement). Real agents combine both extensively.

---

## PART A: CONDITIONAL WORKFLOWS

---

## 2. Conditional Workflow Fundamentals

### 2.1 Definition & Core Concept

> **Conditional Workflow:** A workflow where execution follows **exactly one** of multiple possible paths based on a condition evaluated at runtime. Like `if/elif/else` in programming, but as graph edges.

```
CONDITIONAL vs PARALLEL:
─────────────────────────────────────────────────────────────────────────────
PARALLEL:                    CONDITIONAL:
────────────                ────────────
A → [B, C] → D               A → (cond) → B → D
   │    │                       │
   ▼    ▼                       ▼
B and C run              Only ONE of B or C runs
SIMULTANEOUSLY           based on condition
                         
MERGE results            No merge needed (single path)
```

### 2.2 LangGraph Conditional Edge API

```python
# CORE API: add_conditional_edges
graph.add_conditional_edges(
    source_node,           # Where branching starts
    router_function,       # Function that returns next node name
    path_mapping           # Dict: router_return_value → node_name
)

# ROUTER FUNCTION SIGNATURE:
def router(state: State) -> str:
    # Evaluate condition on state
    # Return string matching path_mapping key
    if state["value"] > 0:
        return "positive_path"
    elif state["value"] == 0:
        return "zero_path"
    return "negative_path"

# PATH MAPPING:
graph.add_conditional_edges("source", router, {
    "positive_path": "node_a",
    "zero_path": "node_b", 
    "negative_path": "node_c"
})
```

### 2.3 Router Patterns

```python
# PATTERN 1: Simple value-based routing
def simple_router(state):
    return "high" if state["score"] > 0.8 else "low"

# PATTERN 2: Multi-condition routing
def multi_router(state):
    if state["error"]:
        return "handle_error"
    elif state["needs_human"]:
        return "human_review"
    elif state["score"] > threshold:
        return "auto_approve"
    return "review"

# PATTERN 3: LLM-based routing (semantic)
def llm_router(state):
    prompt = f"Classify: {state['input']}. Categories: technical, billing, general"
    category = llm.invoke(prompt).strip().lower()
    return category  # Must match path_mapping keys

# PATTERN 4: Router with state update (Command)
def router_with_update(state):
    return Command(
        goto="next_node",
        update={"routed_at": datetime.now(), "route": "chosen_path"}
    )
```

---

## 3. Example 1: Quadratic Equation Solver (Non-LLM)

### 3.1 Problem Analysis

```
QUADRATIC EQUATION: ax² + bx + c = 0

DISCRIMINANT (Δ) = b² - 4ac

THREE CONDITIONS:
┌─────────────────┬────────────────────────────────────────────┐
│ Condition       │ Roots                                      │
├─────────────────┼────────────────────────────────────────────┤
│ Δ > 0           │ Two DISTINCT real roots                    │
│                 │ x₁ = (-b + √Δ) / 2a                        │
│                 │ x₂ = (-b - √Δ) / 2a                        │
├─────────────────┼────────────────────────────────────────────┤
│ Δ = 0           │ ONE REPEATED real root                     │
│                 │ x = -b / 2a                                │
├─────────────────┼────────────────────────────────────────────┤
│ Δ < 0           │ NO REAL roots (complex)                    │
│                 │ "No real solutions"                        │
└─────────────────┴────────────────────────────────────────────┘
```

### 3.2 Complete Implementation

```python
# ============================================
# QUADRATIC EQUATION SOLVER - CONDITIONAL WORKFLOW
# ============================================

from langgraph.graph import StateGraph, START, END
from typing import TypedDict
import math

# 1. STATE DEFINITION
class QuadState(TypedDict):
    a: float          # Coefficient a
    b: float          # Coefficient b
    c: float          # Coefficient c
    equation: str     # Formatted equation string
    discriminant: float  # Δ = b² - 4ac
    result: str       # Final result message

# 2. NODES

def show_equation(state: QuadState) -> QuadState:
    """Node 1: Display the equation"""
    a, b, c = state["a"], state["b"], state["c"]
    
    # Build equation string nicely
    terms = []
    if a != 0:
        terms.append(f"{a}x²" if a != 1 else "x²")
    if b != 0:
        sign = "+" if b > 0 else ""
        terms.append(f"{sign}{b}x" if b != 1 else f"{sign}x")
    if c != 0:
        sign = "+" if c > 0 else ""
        terms.append(f"{sign}{c}")
    
    equation = " ".join(terms) + " = 0"
    print(f"Equation: {equation}")
    
    return {"equation": equation}

def calculate_discriminant(state: QuadState) -> QuadState:
    """Node 2: Calculate Δ = b² - 4ac"""
    a, b, c = state["a"], state["b"], state["c"]
    discriminant = b**2 - 4*a*c
    print(f"Discriminant (Δ) = {discriminant}")
    return {"discriminant": discriminant}

def two_real_roots(state: QuadState) -> QuadState:
    """Branch 1: Δ > 0 → Two distinct real roots"""
    a, b = state["a"], state["b"]
    d = state["discriminant"]
    sqrt_d = math.sqrt(d)
    
    root1 = (-b + sqrt_d) / (2*a)
    root2 = (-b - sqrt_d) / (2*a)
    
    result = f"Two distinct real roots:\nx₁ = {root1:.4f}\nx₂ = {root2:.4f}"
    print(result)
    return {"result": result}

def one_repeated_root(state: QuadState) -> QuadState:
    """Branch 2: Δ = 0 → One repeated root"""
    a, b = state["a"], state["b"]
    root = -b / (2*a)
    
    result = f"One repeated real root:\nx = {root:.4f}"
    print(result)
    return {"result": result}

def no_real_roots(state: QuadState) -> QuadState:
    """Branch 3: Δ < 0 → No real roots"""
    a, b = state["a"], state["b"]
    d = state["discriminant"]
    sqrt_abs_d = math.sqrt(abs(d))
    real_part = -b / (2*a)
    imag_part = sqrt_abs_d / (2*a)
    
    result = f"No real roots (complex):\nx₁ = {real_part:.4f} + {imag_part:.4f}i\nx₂ = {real_part:.4f} - {imag_part:.4f}i"
    print(result)
    return {"result": result}

# 3. ROUTER FUNCTION
def discriminant_router(state: QuadState) -> str:
    """Route based on discriminant value"""
    d = state["discriminant"]
    if d > 0:
        return "two_real"
    elif d == 0:
        return "one_repeated"
    return "no_real"

# 4. BUILD GRAPH
graph = StateGraph(QuadState)

# Add all nodes
graph.add_node("show_equation", show_equation)
graph.add_node("calc_discriminant", calculate_discriminant)
graph.add_node("two_real_roots", two_real_roots)
graph.add_node("one_repeated_root", one_repeated_root)
graph.add_node("no_real_roots", no_real_roots)

# Sequential edges to decision point
graph.add_edge(START, "show_equation")
graph.add_edge("show_equation", "calc_discriminant")

# CONDITIONAL EDGES from discriminant calculation
graph.add_conditional_edges(
    "calc_discriminant",
    discriminant_router,
    {
        "two_real": "two_real_roots",
        "one_repeated": "one_repeated_root",
        "no_real": "no_real_roots"
    }
)

# All branches converge to END
graph.add_edge("two_real_roots", END)
graph.add_edge("one_repeated_root", END)
graph.add_edge("no_real_roots", END)

# 5. COMPILE & TEST
app = graph.compile()

# Test cases
test_cases = [
    {"a": 1, "b": -5, "c": 6},    # Δ = 25-24=1 > 0: Two real (2, 3)
    {"a": 1, "b": -4, "c": 4},    # Δ = 16-16=0: Repeated (2)
    {"a": 1, "b": 2, "c": 5},     # Δ = 4-20=-16 < 0: Complex
    {"a": 2, "b": 7, "c": 3},     # Δ = 49-24=25 > 0: Two real
]

for i, case in enumerate(test_cases):
    print(f"\n{'='*50}")
    print(f"TEST CASE {i+1}: {case}")
    print(f"{'='*50}")
    result = app.invoke(case)
    print(f"FINAL: {result['result']}")
```

### 3.3 Execution Flow Visualization

```
TEST CASE: a=1, b=-5, c=6 (Δ = 1 > 0)
─────────────────────────────────────────────────────────────────────────────
START
  │
  ▼
show_equation          → Prints: "1x² -5x +6 = 0"
  │
  ▼
calc_discriminant      → Calculates: Δ = (-5)² - 4(1)(6) = 1
  │
  ▼
discriminant_router    → Returns: "two_real" (since 1 > 0)
  │
  ▼
two_real_roots         → Computes: x₁ = 3.0, x₂ = 2.0
  │
  ▼
END
```

---

## 4. Example 2: Customer Support Sentiment Router (LLM-Based)

### 4.1 Workflow Overview

```
CUSTOMER SUPPORT WORKFLOW:
─────────────────────────────────────────────────────────────────────────────
Input: Customer Review Text
       │
       ▼
┌──────────────────┐
│ FIND SENTIMENT   │  ← LLM classifies: positive / negative / neutral
└────────┬─────────┘
         │
         ▼ (Conditional Edge)
    ┌────┴────┐
    │         │
    ▼         ▼
┌────────┐ ┌─────────┐
│POSITIVE│ │NEGATIVE │  ← Different response strategies
│RESPONSE│ │DIAGNOSIS│
└───┬────┘ └────┬────┘
    │           │
    ▼           ▼
┌───────┐ ┌─────────┐
│RESPOND│ │DIAGNOSE │  ← Negative: LLM diagnoses issue
└───┬───┘ └────┬────┘
    │          │
    ▼          ▼
    END    ┌─────────┐
           │NEGATIVE │
           │RESPONSE │
           └────┬────┘
                ▼
                END
```

### 4.2 Complete Implementation

```python
# ============================================
# CUSTOMER SUPPORT SENTIMENT ROUTER (LLM-BASED)
# ============================================

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from typing import TypedDict, Annotated
import operator

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 1. STATE DEFINITION
class SupportState(TypedDict):
    review: str
    sentiment: str           # positive / negative / neutral
    diagnosis: dict          # For negative: issue_type, tone, urgency
    response: str            # Final response to customer

# 2. PROMPTS

SENTIMENT_PROMPT = ChatPromptTemplate.from_template("""
Classify the sentiment of this customer review as EXACTLY ONE of:
- positive
- negative  
- neutral

Review: {review}

Return ONLY the sentiment word (positive/negative/neutral).
""")

DIAGNOSIS_PROMPT = ChatPromptTemplate.from_template("""
Analyze this NEGATIVE customer review and provide a JSON diagnosis:

Review: {review}

Return JSON with these exact keys:
{{
    "issue_type": "bug|performance|usability|billing|other",
    "tone": "frustrated|angry|disappointed|confused|urgent",
    "urgency": "low|medium|high|critical",
    "summary": "one sentence summary of the issue"
}}
""")

POSITIVE_RESPONSE_PROMPT = ChatPromptTemplate.from_template("""
Write a warm, appreciative response to this POSITIVE review:

Review: {review}

Guidelines:
- Thank them genuinely
- Mention specific praise they gave
- Keep it professional but warm
- 2-3 sentences max
""")

NEGATIVE_RESPONSE_PROMPT = ChatPromptTemplate.from_template("""
Write a helpful, empathetic response to this NEGATIVE review:

Review: {review}
Diagnosis: {diagnosis}

Guidelines:
- Acknowledge their specific issue
- Show empathy for their tone ({tone})
- Address urgency ({urgency})
- Provide clear next steps
- Apologize sincerely
- 3-4 sentences max
""")

# 3. NODES

def find_sentiment(state: SupportState) -> SupportState:
    """Node 1: LLM classifies sentiment"""
    chain = SENTIMENT_PROMPT | llm | StrOutputParser()
    sentiment = chain.invoke({"review": state["review"]}).strip().lower()
    
    # Validate
    valid = ["positive", "negative", "neutral"]
    if sentiment not in valid:
        sentiment = "neutral"
    
    print(f"Sentiment: {sentiment}")
    return {"sentiment": sentiment}

def positive_response(state: SupportState) -> SupportState:
    """Branch: Positive review → Appreciation response"""
    chain = POSITIVE_RESPONSE_PROMPT | llm | StrOutputParser()
    response = chain.invoke({"review": state["review"]})
    print(f"Positive Response: {response}")
    return {"response": response}

def run_diagnosis(state: SupportState) -> SupportState:
    """Branch: Negative review → Diagnose issue"""
    chain = DIAGNOSIS_PROMPT | llm | JsonOutputParser()
    diagnosis = chain.invoke({"review": state["review"]})
    print(f"Diagnosis: {diagnosis}")
    return {"diagnosis": diagnosis}

def negative_response(state: SupportState) -> SupportState:
    """After diagnosis: Generate empathetic response"""
    diagnosis = state["diagnosis"]
    chain = NEGATIVE_RESPONSE_PROMPT | llm | StrOutputParser()
    response = chain.invoke({
        "review": state["review"],
        "diagnosis": diagnosis,
        "tone": diagnosis.get("tone", "frustrated"),
        "urgency": diagnosis.get("urgency", "medium")
    })
    print(f"Negative Response: {response}")
    return {"response": response}

def neutral_response(state: SupportState) -> SupportState:
    """Branch: Neutral review → Standard acknowledgment"""
    response = "Thank you for your feedback. We appreciate you taking the time to share your thoughts."
    print(f"Neutral Response: {response}")
    return {"response": response}

# 4. ROUTER FUNCTION
def sentiment_router(state: SupportState) -> str:
    """Route based on sentiment classification"""
    return state["sentiment"]  # Returns: "positive", "negative", or "neutral"

# 5. BUILD GRAPH
graph = StateGraph(SupportState)

# Add nodes
graph.add_node("find_sentiment", find_sentiment)
graph.add_node("positive_response", positive_response)
graph.add_node("run_diagnosis", run_diagnosis)
graph.add_node("negative_response", negative_response)
graph.add_node("neutral_response", neutral_response)

# Edges
graph.add_edge(START, "find_sentiment")

# CONDITIONAL: Route based on sentiment
graph.add_conditional_edges(
    "find_sentiment",
    sentiment_router,
    {
        "positive": "positive_response",
        "negative": "run_diagnosis",   # Negative goes to diagnosis first
        "neutral": "neutral_response"
    }
)

# Positive & Neutral go directly to END
graph.add_edge("positive_response", END)
graph.add_edge("neutral_response", END)

# Negative: Diagnosis → Response → END
graph.add_edge("run_diagnosis", "negative_response")
graph.add_edge("negative_response", END)

# 6. COMPILE & TEST
app = graph.compile()

# Test cases
test_reviews = [
    # Positive
    "I've been using this app for about a month and I must say the user interface is incredibly clean and intuitive. Everything is exactly where you'd expect it to be. It's rare to find something that just works without needing a tutorial. Great job to the design team!",
    
    # Negative - Bug
    "I've been trying to log in for over an hour now and the app keeps freezing on the authentication screen. I even tried reinstalling it but no luck. This kind of bug is unacceptable especially when it affects basic functionality.",
    
    # Negative - Performance
    "The app is so slow it's unusable. Every screen takes 10+ seconds to load. I have a brand new phone so it's not my device. Please fix the performance issues.",
    
    # Neutral
    "The app works fine. It does what it says. Nothing amazing but nothing broken either.",
]

for i, review in enumerate(test_reviews):
    print(f"\n{'='*60}")
    print(f"TEST {i+1}: {review[:50]}...")
    print(f"{'='*60}")
    result = app.invoke({"review": review})
    print(f"\nFINAL RESPONSE:\n{result['response']}")
```

### 4.3 Key Patterns Demonstrated

| Pattern | Quadratic Example | Support Example |
|---------|-------------------|-----------------|
| **Router Source** | Deterministic (math) | LLM-based (semantic) |
| **Branch Count** | 3 (mutually exclusive) | 3 (mutually exclusive) |
| **Branch Complexity** | Simple math | LLM calls in branches |
| **Convergence** | All → END | Positive/Neutral → END; Negative → Diagnosis → Response → END |
| **State Updates** | Single result field | Diagnosis dict + Response |

---

## 5. Advanced Conditional Patterns

### 5.1 Nested Conditionals

```python
# CONDITIONAL WITHIN CONDITIONAL
def primary_router(state):
    if state["type"] == "technical":
        return "technical_router"
    return "general"

def technical_router(state):
    if state["severity"] == "critical":
        return "escalate"
    elif state["component"] == "database":
        return "db_team"
    return "dev_team"

graph.add_conditional_edges("classify", primary_router, {
    "technical_router": "technical_router",
    "general": "general_handler"
})

graph.add_conditional_edges("technical_router", technical_router, {
    "escalate": "escalate_node",
    "db_team": "db_node",
    "dev_team": "dev_node"
})
```

### 5.2 Router with Multiple Return Values (Command)

```python
from langgraph.types import Command

def advanced_router(state):
    """Router that also updates state"""
    if state["score"] > 0.9:
        return Command(
            goto="auto_approve",
            update={"approval": "auto", "approved_by": "system"}
        )
    elif state["score"] > 0.5:
        return Command(
            goto="human_review",
            update={"approval": "pending", "reviewer": assign_reviewer()}
        )
    return Command(
        goto="reject",
        update={"approval": "rejected", "reason": "low_score"}
    )

graph.add_conditional_edges("evaluate", advanced_router, {
    "auto_approve": "approve_node",
    "human_review": "review_node",
    "reject": "reject_node"
})
```

### 5.3 Dynamic Path Mapping

```python
# PATH MAPPING DETERMINED AT RUNTIME
def dynamic_router(state):
    # Returns node name directly (must exist in graph)
    available_handlers = get_available_handlers(state["category"])
    if state["priority"] in available_handlers:
        return state["priority"]
    return "default_handler"

# Path mapping built dynamically
graph.add_conditional_edges(
    "route",
    dynamic_router,
    path_map=lambda: get_current_path_map()  # Callable for dynamic mapping
)
```

---

## PART B: ITERATIVE WORKFLOWS

---

## 6. Iterative Workflow Fundamentals

### 6.1 Definition & Core Concept

> **Iterative Workflow:** A workflow that **repeats a sequence of steps** until a termination condition is met. Each iteration refines the output based on feedback/evaluation. Also called **Evaluator-Optimizer** pattern.

```
ITERATIVE WORKFLOW (Evaluator-Optimizer):
─────────────────────────────────────────────────────────────────────────────
                    ┌─────────────────────┐
                    │   GENERATE          │  ← Create initial draft
                    │   (Draft v1)        │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   EVALUATE          │  ← Score quality, give feedback
                    │   (Score + Feedback)│
                    └──────────┬──────────┘
                               │
                    ┌──────────┴────────────┐
                    │                       │
                 Pass?                    Fail?
                    │                       │
                    ▼                       ▼
             ┌───────────┐          ┌──────────────┐
             │  OUTPUT   │          │   REFINE     │
             │  (Done)   │          │  (Draft v2)  │
             └───────────┘          └──────┬───────┘
                                           │
                                      (Loop back)
                                           │
                                           ▼
                              ┌─────────────────────┐
                              │   EVALUATE          │
                              │   (Score + Feedback)│
                              └──────────┬──────────┘
                                         │
                               ┌─────────┴──────┐
                               │                │
                             Pass?           Fail?
                              │                │
                              ▼                ▼
                         ┌───────────┐   ┌──────────────┐
                         │  OUTPUT   │   │   REFINE     │
                         │  (Done)   │   │  (Draft v3)  │
                         └───────────┘   └──────┬───────┘
                                                │
                                       (Max iterations?)
                                               │
                                               ▼
                                         ┌───────────────┐
                                         │  FORCE OUTPUT │
                                         │  (Best so far)│
                                         └───────────────┘
```

### 6.2 Key Components

| Component | Purpose | Implementation |
|-----------|---------|----------------|
| **Generator** | Creates/improves draft | LLM with prompt + previous feedback |
| **Evaluator** | Scores quality, gives feedback | LLM with rubric or deterministic checks |
| **Condition** | Decides continue/stop | Score threshold + max iterations |
| **State** | Tracks iteration, draft, feedback | iteration count, current_draft, feedback, score |

---

## 7. Example: Essay Writer with Quality Loop

### 7.1 Complete Implementation

```python
# ============================================
# ITERATIVE ESSAY WRITER - EVALUATOR-OPTIMIZER PATTERN
# ============================================

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from typing import TypedDict, Annotated
import operator

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 1. STATE DEFINITION
class EssayState(TypedDict):
    topic: str
    target_audience: str
    word_count_target: int
    
    # Iteration tracking
    iteration: int
    max_iterations: int
    
    # Content evolution
    current_draft: str
    feedback: str
    quality_score: float
    
    # History (for debugging/analysis)
    draft_history: Annotated[list, operator.add]
    score_history: Annotated[list, operator.add]
    
    # Final
    final_essay: str

# 2. PROMPTS

GENERATE_PROMPT = ChatPromptTemplate.from_template("""
Write a {word_count_target}-word essay on: "{topic}"
Target audience: {target_audience}

{feedback_section}

Guidelines:
- Clear structure: Introduction, Body, Conclusion
- Engaging and informative
- Appropriate tone for {target_audience}
- Approximately {word_count_target} words
""")

EVALUATE_PROMPT = ChatPromptTemplate.from_template("""
Evaluate this essay on: "{topic}"
Target audience: {target_audience}

Essay:
{essay}

Score on these criteria (0-10 each):
1. Relevance to topic
2. Structure & organization
3. Clarity & readability
4. Engagement for {target_audience}
5. Word count adherence (~{word_count_target} words)

Return JSON:
{{
    "scores": {{"relevance": 0, "structure": 0, "clarity": 0, "engagement": 0, "word_count": 0}},
    "overall_score": 0.0,
    "feedback": "Specific, actionable feedback for improvement",
    "passes": true/false
}}

Passing threshold: overall_score >= 8.0
""")

REFINE_PROMPT = ChatPromptTemplate.from_template("""
Improve this essay based on the feedback:

Original Topic: {topic}
Target Audience: {target_audience}
Word Count Target: {word_count_target}

Current Draft:
{current_draft}

Feedback:
{feedback}

Previous Score: {quality_score}/10

Write an IMPROVED version addressing all feedback points.
Maintain ~{word_count_target} words.
""")

# 3. NODES

def generate_draft(state: EssayState) -> EssayState:
    """Generator: Create initial or refined draft"""
    iteration = state.get("iteration", 0) + 1
    
    if iteration == 1:
        feedback_section = ""
    else:
        feedback_section = f"Previous Feedback:\n{state['feedback']}\n\nPrevious Score: {state['quality_score']}/10\n\nIMPROVE based on this feedback."
    
    prompt = GENERATE_PROMPT.format(
        topic=state["topic"],
        target_audience=state["target_audience"],
        word_count_target=state["word_count_target"],
        feedback_section=feedback_section
    )
    
    draft = llm.invoke(prompt).content
    
    # Track history
    draft_history = state.get("draft_history", []) + [draft]
    
    return {
        "current_draft": draft,
        "iteration": iteration,
        "draft_history": draft_history
    }

def evaluate_draft(state: EssayState) -> EssayState:
    """Evaluator: Score and provide feedback"""
    chain = EVALUATE_PROMPT | llm | JsonOutputParser()
    
    evaluation = chain.invoke({
        "topic": state["topic"],
        "target_audience": state["target_audience"],
        "word_count_target": state["word_count_target"],
        "essay": state["current_draft"]
    })
    
    score = evaluation["overall_score"]
    feedback = evaluation["feedback"]
    passes = evaluation["passes"]
    
    # Track score history
    score_history = state.get("score_history", []) + [score]
    
    print(f"Iteration {state['iteration']}: Score = {score}/10")
    print(f"Feedback: {feedback[:100]}...")
    
    return {
        "quality_score": score,
        "feedback": feedback,
        "score_history": score_history,
        "passes": passes
    }

def should_continue(state: EssayState) -> str:
    """Router: Continue refining or output final"""
    if state.get("passes", False):
        return "finalize"
    
    if state["iteration"] >= state.get("max_iterations", 3):
        print(f"Max iterations ({state['max_iterations']}) reached. Outputting best draft.")
        return "finalize"
    
    return "refine"

def refine_draft(state: EssayState) -> EssayState:
    """Refiner: Improve draft based on feedback"""
    chain = REFINE_PROMPT | llm | StrOutputParser()
    
    refined = chain.invoke({
        "topic": state["topic"],
        "target_audience": state["target_audience"],
        "word_count_target": state["word_count_target"],
        "current_draft": state["current_draft"],
        "feedback": state["feedback"],
        "quality_score": state["quality_score"]
    })
    
    return {"current_draft": refined}

def finalize(state: EssayState) -> EssayState:
    """Finalize: Polish and output"""
    # Select best draft (highest score)
    draft_history = state.get("draft_history", [])
    score_history = state.get("score_history", [])
    
    if score_history:
        best_idx = score_history.index(max(score_history))
        best_draft = draft_history[best_idx]
    else:
        best_draft = state["current_draft"]
    
    return {"final_essay": best_draft}

# 4. BUILD GRAPH
graph = StateGraph(EssayState)

graph.add_node("generate", generate_draft)
graph.add_node("evaluate", evaluate_draft)
graph.add_node("refine", refine_draft)
graph.add_node("finalize", finalize)

# Edges
graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")

# CONDITIONAL: Loop or exit
graph.add_conditional_edges(
    "evaluate",
    should_continue,
    {
        "refine": "refine",
        "finalize": "finalize"
    }
)

graph.add_edge("refine", "generate")  # Loop back to generate (with feedback)
graph.add_edge("finalize", END)

# 5. COMPILE & TEST
app = graph.compile()

# Test
test_inputs = [
    {
        "topic": "The Impact of AI on Modern Education",
        "target_audience": "high school teachers",
        "word_count_target": 800,
        "max_iterations": 3
    },
    {
        "topic": "How to Build a Personal Brand on LinkedIn",
        "target_audience": "college students",
        "word_count_target": 600,
        "max_iterations": 2
    },
]

for i, test_input in enumerate(test_inputs):
    print(f"\n{'='*60}")
    print(f"ESSAY TEST {i+1}: {test_input['topic']}")
    print(f"{'='*60}")
    
    result = app.invoke(test_input)
    
    print(f"\nFINAL ESSAY (Iteration {result['iteration']}, Best Score: {max(result.get('score_history', [0])):.1f}/10):")
    print(f"{result['final_essay'][:500]}...")
    print(f"\nFull history: {len(result.get('draft_history', []))} drafts, scores: {result.get('score_history', [])}")
```

### 7.2 Execution Flow

```
TEST: AI in Education, max_iterations=3
─────────────────────────────────────────────────────────────────────────────
START
  │
  ▼
generate (v1)          → Draft 1 created
  │
  ▼
evaluate               → Score: 6.5/10, Feedback: "Needs more examples..."
  │
  ▼
should_continue        → "refine" (6.5 < 8.0, iter=1 < 3)
  │
  ▼
refine                 → Improved draft with examples
  │
  ▼
generate (v2)          → Draft 2 created (with feedback context)
  │
  ▼
evaluate               → Score: 7.8/10, Feedback: "Good, but conclusion weak"
  │
  ▼
should_continue        → "refine" (7.8 < 8.0, iter=2 < 3)
  │
  ▼
refine                 → Strengthen conclusion
  │
  ▼
generate (v3)          → Draft 3 created
  │
  ▼
evaluate               → Score: 8.5/10, Feedback: "Excellent!"
  │
  ▼
should_continue        → "finalize" (8.5 >= 8.0) ✓
  │
  ▼
finalize               → Select best (v3), output
  │
  ▼
END
```

---

## 8. Advanced Iterative Patterns

### 8.1 Multiple Evaluation Criteria

```python
def multi_criteria_evaluator(state):
    """Evaluate on multiple dimensions with different thresholds"""
    
    evaluations = {}
    
    # Criterion 1: Factual accuracy
    evaluations["factual"] = evaluate_factual(state["draft"])
    
    # Criterion 2: Style/tone
    evaluations["style"] = evaluate_style(state["draft"], state["tone"])
    
    # Criterion 3: Completeness
    evaluations["complete"] = evaluate_completeness(state["draft"], state["requirements"])
    
    # Criterion 4: Safety
    evaluations["safety"] = evaluate_safety(state["draft"])
    
    # Aggregate
    all_pass = all(e["passes"] for e in evaluations.values())
    min_score = min(e["score"] for e in evaluations.values())
    
    # Combined feedback
    feedback = "\n".join([
        f"{k}: {e['feedback']}" 
        for k, e in evaluations.items() if not e["passes"]
    ])
    
    return {
        "evaluations": evaluations,
        "overall_score": min_score,
        "feedback": feedback,
        "all_pass": all_pass
    }

def should_continue_multi(state):
    if state.get("all_pass", False):
        return "finalize"
    if state["iteration"] >= state["max_iterations"]:
        return "finalize"
    return "refine"
```

### 8.2 Human-in-the-Loop Iteration

```python
from langgraph.types import interrupt, Command

def human_evaluation(state):
    """Pause for human review"""
    decision = interrupt({
        "type": "essay_review",
        "draft": state["current_draft"],
        "iteration": state["iteration"],
        "auto_score": state["quality_score"],
        "feedback": state["feedback"]
    })
    
    # Human can: approve, request_changes, provide_custom_feedback
    action = decision.get("action", "approve")
    
    if action == "approve":
        return {"passes": True, "human_approved": True}
    elif action == "request_changes":
        return {
            "passes": False,
            "feedback": decision.get("custom_feedback", state["feedback"])
        }
    return {"passes": False}  # Default: continue refining

def should_continue_human(state):
    if state.get("human_approved", False):
        return "finalize"
    if state.get("passes", False):
        return "finalize"
    if state["iteration"] >= state["max_iterations"]:
        return "finalize"
    return "refine"
```

### 8.3 Parallel Evaluation (Ensemble)

```python
def parallel_evaluation(state):
    """Run multiple evaluators in parallel"""
    from langgraph.types import Send
    
    evaluators = [
        ("factual", evaluate_factual),
        ("style", evaluate_style),
        ("structure", evaluate_structure),
        ("engagement", evaluate_engagement),
    ]
    
    return [
        Send("evaluator", {"draft": state["current_draft"], "evaluator_type": name})
        for name, _ in evaluators
    ]

def aggregator(state):
    """Combine parallel evaluation results"""
    evaluations = state.get("evaluations", {})
    
    # Weighted average
    weights = {"factual": 0.4, "style": 0.2, "structure": 0.2, "engagement": 0.2}
    weighted_score = sum(
        e["score"] * weights.get(name, 0) 
        for name, e in evaluations.items()
    )
    
    all_pass = all(e["passes"] for e in evaluations.values())
    feedback = combine_feedback(evaluations)
    
    return {
        "overall_score": weighted_score,
        "all_pass": all_pass,
        "feedback": feedback
    }
```

---

## 9. Combining Conditional + Iterative (Real Agent Patterns)

### 9.1 Agent with Routing + Refinement Loops

```python
# ============================================
# COMPLETE AGENT: ROUTING + ITERATIVE REFINEMENT
# ============================================

class AgentState(TypedDict):
    user_request: str
    task_type: str           # research, code, writing, analysis
    current_draft: str
    iteration: int
    max_iterations: int
    quality_score: float
    feedback: str
    final_output: str

def classify_task(state):
    """Conditional: Route to specialized handler"""
    prompt = f"Classify: {state['user_request']}. Types: research, code, writing, analysis"
    task_type = llm.invoke(prompt).strip().lower()
    return {"task_type": task_type}

def task_router(state):
    return state["task_type"]

# Task-specific subgraphs (each can have their own iterative loops)
def research_agent(state): ...
def code_agent(state): ...
def writing_agent(state): ...
def analysis_agent(state): ...

graph = StateGraph(AgentState)

graph.add_node("classify", classify_task)
graph.add_node("research", research_agent)      # Has internal iteration
graph.add_node("code", code_agent)              # Has internal iteration
graph.add_node("writing", writing_agent)        # Has internal iteration
graph.add_node("analysis", analysis_agent)      # Has internal iteration

graph.add_edge(START, "classify")

# CONDITIONAL: Route to task-specific agent
graph.add_conditional_edges("classify", task_router, {
    "research": "research",
    "code": "code",
    "writing": "writing",
    "analysis": "analysis"
})

# All agents output to finalize
graph.add_edge("research", "finalize")
graph.add_edge("code", "finalize")
graph.add_edge("writing", "finalize")
graph.add_edge("analysis", "finalize")

graph.add_edge("finalize", END)
```

### 9.2 ReAct Pattern (Reasoning + Acting Loop)

```python
# ReAct: Thought → Action → Observation → Thought...
class ReActState(TypedDict):
    question: str
    thought: str
    action: str
    action_input: str
    observation: str
    iteration: int
    max_iterations: int
    final_answer: str

def think(state):
    """Reason about next step"""
    prompt = f"""
    Question: {state['question']}
    Previous: {state.get('observation', 'None')}
    
    Think about what to do next.
    Return: {{"thought": "...", "action": "tool_name", "action_input": "..."}}
    """
    result = llm.invoke(prompt)
    parsed = parse_json(result)
    return {"thought": parsed["thought"], "action": parsed["action"], "action_input": parsed["action_input"]}

def act(state):
    """Execute tool"""
    result = TOOLS[state["action"]](state["action_input"])
    return {"observation": result}

def should_continue_react(state):
    if "final_answer" in state.get("observation", "").lower():
        return "finalize"
    if state["iteration"] >= state["max_iterations"]:
        return "finalize"
    return "think"

graph = StateGraph(ReActState)
graph.add_node("think", think)
graph.add_node("act", act)
graph.add_edge(START, "think")
graph.add_edge("think", "act")
graph.add_conditional_edges("act", should_continue_react, {
    "think": "think",
    "finalize": "finalize"
})
graph.add_edge("finalize", END)
```

---

## 10. State Management for Loops

### 10.1 Tracking Iteration History

```python
class IterativeState(TypedDict):
    # Core
    draft: str
    iteration: int
    max_iterations: int
    
    # History (use reducers for accumulation)
    drafts: Annotated[list, operator.add]
    scores: Annotated[list, operator.add]
    feedbacks: Annotated[list, operator.add]
    
    # Best tracking
    best_draft: str
    best_score: float

def generate_with_history(state):
    iteration = state.get("iteration", 0) + 1
    draft = generate_draft(state)
    
    return {
        "draft": draft,
        "iteration": iteration,
        "drafts": [draft],  # Appended via reducer
    }

def evaluate_with_history(state):
    score, feedback = evaluate(state["draft"])
    
    # Update best if improved
    best_score = state.get("best_score", 0)
    best_draft = state.get("best_draft", "")
    
    if score > best_score:
        best_score = score
        best_draft = state["draft"]
    
    return {
        "quality_score": score,
        "feedback": feedback,
        "scores": [score],
        "feedbacks": [feedback],
        "best_score": best_score,
        "best_draft": best_draft,
    }
```

### 10.2 Early Stopping Conditions

```python
def should_continue_advanced(state):
    """Multiple stopping criteria"""
    
    # 1. Quality threshold met
    if state.get("quality_score", 0) >= state.get("quality_threshold", 8.0):
        return "finalize"
    
    # 2. Max iterations
    if state["iteration"] >= state["max_iterations"]:
        return "finalize"
    
    # 3. Convergence (score not improving)
    scores = state.get("scores", [])
    if len(scores) >= 3:
        recent = scores[-3:]
        if max(recent) - min(recent) < 0.1:  # Plateau
            return "finalize"
    
    # 4. Time budget (if tracked)
    if state.get("elapsed_time", 0) > state.get("time_budget", 60):
        return "finalize"
    
    # 5. Cost budget
    if state.get("total_cost", 0) > state.get("cost_budget", 1.0):
        return "finalize"
    
    return "continue"
```

---

## 11. Debugging & Monitoring Iterative Workflows

### 11.1 Streaming Iteration Progress

```python
# Stream with "updates" to see each iteration
async for update in app.astream(input, config, stream_mode="updates"):
    for node, output in update.items():
        if node == "evaluate":
            print(f"📊 Iteration {output.get('iteration')}: Score = {output.get('quality_score')}/10")
        elif node == "generate":
            print(f"✍️  Draft {output.get('iteration')} generated ({len(output.get('current_draft', ''))} chars)")
        elif node == "finalize":
            print(f"✅ Finalized after {output.get('iteration')} iterations")

# Stream with "values" for full state
async for state in app.astream(input, config, stream_mode="values"):
    if "quality_score" in state:
        print(f"Current best: {state.get('best_score', 0):.1f}/10")
```

### 11.2 LangSmith Tracing for Iterations

```python
# LangSmith automatically shows:
# - Each iteration as separate span
# - Score progression over time
# - Token usage per iteration
# - Latency per iteration
# - Feedback content

# Custom tags for filtering
config = {
    "configurable": {"thread_id": "essay-001"},
    "tags": ["iterative", "essay-writer", "v2"],
    "metadata": {"max_iterations": 3, "threshold": 8.0}
}
```

---

## 12. Common Pitfalls & Best Practices

### 12.1 Conditional Pitfalls

| Pitfall | Solution |
|---------|----------|
| **Router returns unknown node** | Validate router output matches path_mapping keys |
| **Mutual exclusion violated** | Ensure conditions are truly exclusive; use `elif` logic |
| **State not updated in branch** | All branches must return compatible state updates |
| **Infinite conditional loop** | Add iteration counter; ensure progress toward terminal condition |
| **Missing path in mapping** | Include `default` path or validate all router outputs covered |

### 12.2 Iterative Pitfalls

| Pitfall | Solution |
|---------|----------|
| **Infinite loop** | Always have `max_iterations` + convergence detection |
| **State grows unbounded** | Use reducers wisely; limit history size |
| **No improvement but continues** | Add convergence detection (plateau) |
| **Feedback not incorporated** | Verify generator prompt includes feedback |
| **Evaluator drifts** | Use fixed rubric; version evaluator prompts |
| **Cost explosion** | Track cost per iteration; set budget limits |

### 12.3 Best Practices Checklist

```python
# CONDITIONAL BEST PRACTICES
✅ Router function is pure (no side effects)
✅ All possible router outputs covered in path_mapping
✅ Conditions are mutually exclusive
✅ Each branch returns compatible state schema
✅ Add logging for branch taken
✅ Test each branch independently

# ITERATIVE BEST PRACTICES
✅ Always set max_iterations (default: 3-5)
✅ Add convergence detection (plateau)
✅ Track best result separately from current
✅ Evaluator uses fixed rubric/prompt
✅ Generator prompt explicitly includes feedback
✅ Stream progress for long-running iterations
✅ Set cost/time budgets
✅ Enable checkpointing for resume
```

---

## 13. Complete Examples Repository

### 13.1 Conditional Examples

| Example | File | Key Concept |
|---------|------|-------------|
| **Quadratic Solver** | `conditional/quadratic.py` | Deterministic 3-way branch |
| **Support Router** | `conditional/support_router.py` | LLM-based 3-way + sub-branch |
| **Code Review Router** | `conditional/code_review.py` | Multi-category → specialized handlers |
| **Nested Conditionals** | `conditional/nested.py` | Router → sub-router |
| **Command Router** | `conditional/command_router.py` | Router with state updates |

### 13.2 Iterative Examples

| Example | File | Key Concept |
|---------|------|-------------|
| **Essay Writer** | `iterative/essay_writer.py` | Evaluator-Optimizer (3 iterations) |
| **Code Generator** | `iterative/code_gen.py` | Generate → Test → Fix loop |
| **SQL Generator** | `iterative/sql_gen.py` | Generate → Validate → Execute → Fix |
| **Translator** | `iterative/translator.py` | Translate → Quality Check → Refine |
| **Human-in-Loop** | `iterative/human_loop.py` | Human reviews each iteration |

### 13.3 Combined Examples

| Example | File | Key Concept |
|---------|------|-------------|
| **Multi-Agent** | `combined/multi_agent.py` | Route → Agent (with internal loops) |
| **ReAct Agent** | `combined/react_agent.py` | Thought→Action→Observation loop |
| **Adaptive Research** | `combined/adaptive_research.py` | Route → Iterative deepen |

---

## 14. Quick Reference: Conditional & Iterative Cheat Sheet

```python
# ============================================
# CONDITIONAL WORKFLOWS
# ============================================

# Basic conditional edge
graph.add_conditional_edges(
    "source_node",
    router_function,           # (state) -> str
    {
        "condition_a": "node_a",
        "condition_b": "node_b",
        "condition_c": "node_c"
    }
)

# Router patterns
def router(state):
    if state["value"] > threshold: return "high"
    elif state["value"] == 0:      return "zero"
    return "low"

# LLM-based router
def llm_router(state):
    return llm.invoke(f"Classify: {state['input']}").strip().lower()

# Command router (with state update)
from langgraph.types import Command
def cmd_router(state):
    return Command(goto="next", update={"routed": True})

# ============================================
# ITERATIVE WORKFLOWS
# ============================================

# Evaluator-Optimizer loop
graph.add_node("generate", generator)
graph.add_node("evaluate", evaluator)
graph.add_node("refine", refiner)
graph.add_node("finalize", finalizer)

graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")

graph.add_conditional_edges("evaluate", should_continue, {
    "refine": "refine",
    "finalize": "finalize"
})

graph.add_edge("refine", "generate")  # Loop back
graph.add_edge("finalize", END)

# Should continue logic
def should_continue(state):
    if state.get("passes", False): return "finalize"
    if state["iteration"] >= state["max_iterations"]: return "finalize"
    return "refine"

# Convergence detection
def should_continue_advanced(state):
    scores = state.get("scores", [])
    if len(scores) >= 3 and max(scores[-3:]) - min(scores[-3:]) < 0.1:
        return "finalize"  # Plateau
    # ... other conditions

# ============================================
# STATE FOR ITERATION
# ============================================

class IterativeState(TypedDict):
    iteration: int
    max_iterations: int
    current_draft: str
    feedback: str
    quality_score: float
    passes: bool
    drafts: Annotated[list, operator.add]
    scores: Annotated[list, operator.add]

# ============================================
# STREAMING MONITORING
# ============================================

async for update in app.astream(input, config, stream_mode="updates"):
    for node, out in update.items():
        if node == "evaluate":
            print(f"Iter {out.get('iteration')}: {out.get('quality_score')}/10")
```

---

## 15. Key Takeaways

### Conditional Workflows
| Concept | Essence |
|---------|---------|
| **Definition** | If/elif/else as graph edges — exactly ONE path executes |
| **Core API** | `add_conditional_edges(source, router, path_mapping)` |
| **Router** | Pure function: `(state) -> str` matching path_mapping keys |
| **Patterns** | Deterministic, LLM-based, Command (with updates), nested |
| **Quadratic Example** | Δ > 0, Δ = 0, Δ < 0 → three mutually exclusive math branches |
| **Support Example** | Sentiment classification → positive/negative/neutral routes |

### Iterative Workflows
| Concept | Essence |
|---------|---------|
| **Definition** | Repeat Generate→Evaluate→Refine until quality threshold or max iterations |
| **Pattern Name** | Evaluator-Optimizer |
| **Core Loop** | generate → evaluate → (continue?) → refine → generate... |
| **Termination** | Quality threshold met OR max iterations OR convergence OR budget |
| **Essay Example** | Draft → Score → Feedback → Refine (max 3 iterations, threshold 8/10) |
| **Advanced** | Multi-criteria, human-in-loop, parallel evaluation, ReAct |

### Combined Power
| Concept | Essence |
|---------|---------|
| **Real Agents** | Route to specialist → Specialist runs iterative refinement |
| **ReAct** | Conditional tool choice + iterative reasoning loop |
| **Adaptive** | Route based on task type, then iterate within specialist |

---

## 16. Resources & References

### Videos
- **Playlist:** https://www.youtube.com/watch?v=yC36gN-rqjo&list=PLKnIA16_RmvYsvB8qkUQuJmJNuiCUJFPL

### Official Documentation
- **Conditional Edges:** https://docs.langchain.com/oss/python/langgraph/graph-api#conditional-edges
- **Iterative Patterns:** https://docs.langchain.com/oss/python/langgraph/concepts/loops
- **Human-in-the-Loop:** https://docs.langchain.com/oss/python/langgraph/interrupts
- **Persistence:** https://docs.langchain.com/oss/python/langgraph/persistence
- **Command API:** https://docs.langchain.com/oss/python/langgraph/api-reference#command
