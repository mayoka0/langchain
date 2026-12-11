---
type: "Workflow"
title: "Agent Execution: Agentic Loops and State Management"
description: "Detailed walkthrough of agent lifecycle, execution loops, state management, tool calling, error handling, and observability in LangChain agents."
tags: ["agents", "agentic-loop", "middleware", "tool-calling", "state-management", "observability"]
verified:
  - by: openwiki/0.5.0
    at: 2026-12-11T08:19:22.346Z
sources:
  - id: openwiki-source-71e882e1ac9757ea8e959a7c
    resource: repo://libs/langchain_v1/langchain/agents/factory.py
  - id: openwiki-source-03e8ca0eebe37feda8566793
    resource: repo://libs/langchain_v1/langchain/agents/middleware/types.py
generated: { by: "openwiki/0.5.0", at: "2026-12-11T08:19:22.346Z" }
---

# Agent Execution: Agentic Loops and State Management

Agent execution in LangChain is built on a composable architecture where language models repeatedly plan, invoke tools, and interpret results in a structured loop. The [`create_agent`][langchain.agents.create_agent] factory function constructs this agentic loop by orchestrating:

1. **Model invocation** with bound tools and system prompt
2. **Middleware composition** (ordered request/response interception)
3. **Tool execution and routing** (looping, termination, or state jumps)
4. **Observability** (tracing, callbacks, state transitions)

This document explains the agent lifecycle, loop control, state management, middleware patterns, error handling, and real-world patterns for production agents.

## Agent Lifecycle: From Initialization to Termination

### Initialization Phase

When `create_agent()` is called, the factory orchestrates a multi-stage initialization:

1. **Resolves the model**: Converts string identifiers (e.g., `"openai:gpt-4o"`) to `BaseChatModel` instances via `init_chat_model()`. Direct model instances are used as-is.

2. **Normalizes tools**: Converts Python callables to `BaseTool` instances via auto-wrapping. Preserves `BaseTool` instances and dict-based provider tools (unchanged). Collects tools from middleware via their `tools` attribute.

3. **Sets up structured output**: If `response_format` is provided, normalizes it to a strategy (ToolStrategy, ProviderStrategy, or AutoStrategy). For AutoStrategy (auto-detection), converts to ToolStrategy upfront to calculate pseudo-tools, with possible replacement later based on model capabilities.

4. **Composes middleware**: Collects middleware hooks by type (before_agent, after_agent, before_model, after_model, wrap_model_call, awrap_model_call, wrap_tool_call, awrap_tool_call). Chains handlers into single composed functions via `_chain_model_call_handlers()` and `_chain_tool_call_wrappers()`. Registers individual hook nodes in the graph (one per middleware instance per hook type).

5. **Merges state schemas**: Combines middleware state schemas in order, then the user's optional `state_schema` parameter (which always wins conflicts). Resolves merged schemas into a single `AgentState` subclass.

6. **Constructs the graph**: Builds a LangGraph `StateGraph` with:
   - Model node (with sync/async support via RunnableCallable)
   - Tools node (ToolNode if tools are present)
   - Individual middleware hook nodes (before_agent, before_model, after_model, after_agent per middleware)
   - Conditional edges for routing based on tool calls, jump_to state, and return_direct flags

7. **Compiles and returns**: Calls `graph.compile()` with checkpointer, store, interrupts, debug mode, name, cache, and transformers (ToolCallTransformer, SubagentTransformer, then middleware and user transformers). Sets recursion limit to 9,999. Returns `CompiledStateGraph` ready for invoke/stream/ainvoke/astream.

### Agent State and State Schema

Every agent operates over an `AgentState` that persists across the execution loop:

```python
class AgentState(TypedDict, Generic[ResponseT]):
    """State schema for the agent."""
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    jump_to: NotRequired[Annotated[JumpTo | None, EphemeralValue]]
    structured_response: NotRequired[Annotated[ResponseT, OmitFromOutput]]
```

**State fields:**
- **`messages`**: Conversation history, merged via `add_messages` reducer (new messages append, not replace).
- **`jump_to`**: Ephemeral routing hint set by middleware to override default flow ("tools", "model", or "end"). Automatically cleared per iteration.
- **`structured_response`**: Parsed output when `response_format` is configured (omitted from input schema).

Middleware can extend `AgentState` via `state_schema` parameter. When multiple middleware extend state, schemas are merged in order with user-provided `state_schema` winning conflicts.

## The Agentic Loop

The core loop iterates through three main phases until a stopping condition is met:

### Phase 1: Model Invocation

The model node calls the language model with the current message history and bound tools. Returns an `AIMessage` with optional `tool_calls`.

**Flow:**
1. `before_model` middleware hooks execute in order (state updates applied via reducers).
2. Invalid tool calls are patched by inserting error ToolMessages into the message history.
3. Model is invoked with system prompt, messages, and bound tools (via wrapped handler if middleware present).
4. `wrap_model_call` middleware intercepts the model execution (outermost-first) and can retry, modify request, rewrite response, or short-circuit.
5. `after_model` middleware hooks execute in reverse order (state updates applied).
6. Response is handled: structured output parsed, invalid tool repair applied.

### Phase 2: Conditional Routing

After the model produces a response, the agent decides what to do next:

- **If `state["jump_to"] == "end"`**: Skip to termination immediately.
- **If `state["jump_to"] == "model"`**: Loop back to `before_model` (bypass tools).
- **If `state["jump_to"] == "tools"`**: Route to tools node (even without tool_calls).
- **If `AIMessage.tool_calls` is present and no pending structured output**: Route to tools node.
- **If structured output tool was called**: Route to termination (instead of looping).
- **If no tool calls and no structured output**: Terminate.

### Phase 3: Tool Execution

If routing to tools, the agent:

1. Matches each tool call to a registered tool by name.
2. Executes the tool (wrapped by middleware `wrap_tool_call` handlers).
3. Applies error handling: exceptions are caught and returned as error `ToolMessage` objects.
4. Returns `ToolMessage` with result, tool call ID, and tool name.
5. Determines routing: 
   - If `return_direct=True` on the executed tool → terminate.
   - If a structured output tool completed successfully → terminate.
   - Otherwise → loop back to `before_model`.

### Loop Termination

The agent stops when:

- The model produces an `AIMessage` with no tool calls and no structured output pending.
- A tool has `return_direct=True` and produces output.
- A structured output tool completes (automatic termination with `ToolStrategy`).
- `state["jump_to"] == "end"` is set by middleware.
- Recursion limit (default 9,999) is exceeded.

**Termination phase:**
1. `after_agent` middleware hooks execute once (cleanup, logging, state finalization).
2. Graph returns final state (messages + optional structured response).

### Control Flow Diagram

```mermaid
graph TD
    START["START"] --> ENTRY["Entry Node<br/>(before_agent or before_model)"]
    ENTRY --> BEFORE_MODEL["before_model hooks<br/>(in loop)"]
    BEFORE_MODEL --> MODEL["Model Node<br/>(invoke LLM)"]
    MODEL --> AFTER_MODEL["after_model hooks<br/>(in loop)"]
    
    AFTER_MODEL --> ROUTE1{jump_to set?}
    ROUTE1 -->|jump_to=='end'| AFTER_AGENT["after_agent hooks<br/>(run once)"]
    ROUTE1 -->|jump_to=='model'| BEFORE_MODEL
    ROUTE1 -->|no jump_to| ROUTE2{Tool calls<br/>present?}
    
    ROUTE2 -->|No| ROUTE3{Structured<br/>output?}
    ROUTE3 -->|Yes| TOOLS["Tools Node<br/>(structured tools)"]
    ROUTE3 -->|No| AFTER_AGENT
    
    ROUTE2 -->|Yes| TOOLS
    TOOLS --> ROUTE4{return_direct<br/>or structured?}
    ROUTE4 -->|Yes| AFTER_AGENT
    ROUTE4 -->|No| BEFORE_MODEL
    
    AFTER_AGENT --> END["END"]
```

## Creating an Agent with `create_agent()`

### Minimal Example

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Results for {query}"

agent = create_agent(
    model="openai:gpt-4o",
    tools=[search],
    system_prompt="You are a helpful assistant"
)

result = agent.invoke({"messages": [{"role": "user", "content": "Search for AI news"}]})
print(result["messages"][-1].content)
```

### Factory Signature

```python
def create_agent(
    model: str | BaseChatModel,
    tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]] | None = None,
    *,
    system_prompt: str | SystemMessage | None = None,
    middleware: Sequence[AgentMiddleware[StateT_co, ContextT]] = (),
    response_format: ResponseFormat[ResponseT] | type[ResponseT] | None = None,
    state_schema: type[AgentState[ResponseT]] | None = None,
    context_schema: type[ContextT] | None = None,
    checkpointer: Checkpointer | None = None,
    store: BaseStore | None = None,
    interrupt_before: list[str] | None = None,
    interrupt_after: list[str] | None = None,
    debug: bool = False,
    name: str | None = None,
    cache: BaseCache[Any] | None = None,
    transformers: Sequence[TransformerFactory] | None = None,
) -> CompiledStateGraph[AgentState[ResponseT], ContextT, InputAgentState, OutputAgentState[ResponseT]]
```

### Key Parameters

| Parameter | Purpose | Notes |
|-----------|---------|-------|
| `model` | Language model | String (e.g., `"openai:gpt-4o"`) or `BaseChatModel` instance |
| `tools` | Tool functions/schemas | `BaseTool`, callables, or dict schemas; can be empty |
| `system_prompt` | System instructions | String or `SystemMessage`; prefixed to every model call |
| `middleware` | Composable interceptors | List of `AgentMiddleware` instances; composed first-to-last |
| `response_format` | Structured output config | `ToolStrategy`, `ProviderStrategy`, Pydantic model, or dict |
| `state_schema` | Custom state extension | `TypedDict` subclass of `AgentState`; overrides middleware schemas |
| `context_schema` | Runtime context type | Type for user-provided context in hooks |
| `checkpointer` | State persistence | `BaseCheckpointer` for chat memory/checkpoints |
| `store` | Cross-thread storage | `BaseStore` for persistent data across conversations |
| `interrupt_before` | Pre-node interrupt | List of node names to interrupt before execution |
| `interrupt_after` | Post-node interrupt | List of node names to interrupt after execution |
| `debug` | Verbose logging | Boolean; prints node execution and state transitions |
| `name` | Graph name | String used for multi-agent systems as subgraph identifier |
| `cache` | Execution cache | `BaseCache` for caching repeated invocations |
| `transformers` | Custom transformers | List of `TransformerFactory` callables for stream processing |

## Graph Construction: Nodes and Edges

The factory constructs a StateGraph with entry and exit points determined by middleware:

### Entry Point Determination

The **graph entry point** (runs once at start, before the loop):
1. If `before_agent` hooks exist → first `before_agent` node
2. Else if `before_model` hooks exist → first `before_model` node
3. Else → `model` node

The **loop entry point** (where tools loop back to):
1. If `before_model` hooks exist → first `before_model` node
2. Else → `model` node

### Exit Point Determination

The **exit point** (runs once at end):
1. If `after_agent` hooks exist → last `after_agent` node
2. Else → `END`

### Conditional Routing

The graph uses conditional edges to implement the agentic loop:

**Model → Tools:**
- Checks for `jump_to` state (priority: 'end' > 'model' > 'tools')
- Fetches last AIMessage and tool calls
- Filters to pending tool calls (not yet answered, not structured output tools)
- If pending calls exist: dispatch as separate tasks via `Send`
- If structured response generated: terminate
- If no pending calls but AIMessage has tool_calls: loop back to model (artificial tool messages injected)
- If no tool calls: terminate

**Tools → Model/Exit:**
- Checks if all executed tools have `return_direct=True` → terminate
- Checks if a structured output tool executed → terminate
- Otherwise: loop back to `before_model` or model

**Model → Model** (when no tools but structured output configured):
- Checks for `jump_to` state
- If structured response generated: terminate
- Otherwise: loop back to model (retry)

## Middleware Composition and Interception

Middleware hooks into the agent execution loop at discrete points with well-defined composition semantics:

### Lifecycle Hooks (State Updates)

These hooks run synchronously and can return optional state updates:

- **`before_agent`**: Runs once at graph start, before first model call
- **`after_agent`**: Runs once at termination, after all tools complete
- **`before_model`**: Runs before each model invocation (each loop iteration)
- **`after_model`**: Runs after model returns, before routing decision

Middleware can set `state["jump_to"]` to override routing: `"model"`, `"tools"`, or `"end"`.

### Interception Hooks (Handler Control)

These hooks receive a `handler` callback to execute the wrapped operation:

- **`wrap_model_call(request, handler)`**: Intercepts model execution
  - Can call `handler(request)` zero or more times (retry)
  - Can modify request (tools, messages, system prompt, response format)
  - Can rewrite response (transform AIMessage/output)
  - Can short-circuit (skip handler entirely)
  - Returns `ModelResponse`, `AIMessage` (auto-converted), or `ExtendedModelResponse` (with optional `Command`)

- **`wrap_tool_call(request, handler)`**: Intercepts tool execution
  - Can call `handler(request)` zero or more times (retry)
  - Can validate arguments before execution
  - Can mock tools or apply usage limits
  - Returns `ToolMessage` or `Command`

### Composition Order

Middleware registered first becomes the **outermost layer**:
- In `wrap_model_call` chain: `[M1, M2, M3]` → M1(M2(M3(model)))
- Control flows inward through stack: M1 → M2 → M3 → model
- Results flow outward: model result → M3 → M2 → M1

For node hooks, middleware is chained sequentially:
- `before_agent`: runs in registration order (M1, M2, M3)
- `before_model`: runs in registration order
- `after_model`: runs in reverse registration order (M3, M2, M1)
- `after_agent`: runs in reverse registration order

### State Schema Merging

When multiple middleware extend `AgentState`:

1. Middleware schemas merged in registration order
2. User-provided `state_schema` applied last (wins conflicts)
3. All schemas resolved to single `AgentState` subclass
4. Example: `[MW1.state_schema, MW2.state_schema, user_schema]`

## Structured Output Handling

The agent supports three strategies for structured responses:

### ProviderStrategy

Uses the model's native structured output API (e.g., OpenAI's JSON mode):

```python
response_format = ProviderStrategy(schema=MySchema)
agent = create_agent(
    model="openai:gpt-4-turbo",
    response_format=response_format,
    ...
)
```

The model handles parsing directly; the agent terminates after a successful response.

### ToolStrategy

Creates pseudo-tools to represent schema fields, forcing the model to call a tool:

```python
response_format = ToolStrategy(schema=MySchema)
agent = create_agent(
    model="anthropic:claude-3-sonnet",
    response_format=response_format,
    ...
)
```

The agent routes to tool execution when the structured output tool is called, then terminates immediately after parsing.

### AutoStrategy

Auto-detects the best strategy based on model capabilities:

```python
agent = create_agent(
    model="openai:gpt-4o",
    response_format=MySchema,  # Raw schema wrapped in AutoStrategy
    ...
)
```

For auto-detection: if model supports `ProviderStrategy`, use it; otherwise fall back to `ToolStrategy`.

## Error Handling and Recovery

### Invalid Tool Calls

If the model generates invalid tool calls (bad arguments or unknown tool names), the agent:

1. Patches messages with error `ToolMessage` objects before retrying
2. Loops back to the model with error context
3. Middleware can intercept via `wrap_model_call` or `after_model` hooks

Invalid calls never reach the tool execution layer.

### Tool Execution Errors

If a tool raises an exception:

1. `ToolNode` catches the exception
2. Returns `ToolMessage` with status='error' and error message
3. Agent loops back to model with error context
4. Middleware `wrap_tool_call` can intercept for custom error handling

### Structured Output Validation

If structured output parsing fails:

1. Agent catches `StructuredOutputValidationError`
2. If retry configured: injects error message, loops back to model
3. If no retry: raises exception and terminates

## Execution Modes

The returned `CompiledStateGraph` supports multiple execution patterns:

### Synchronous

```python
# Single invocation
result = agent.invoke(
    {"messages": [{"role": "user", "content": "..."}]},
    config={"recursion_limit": 25}
)

# Streaming updates
for chunk in agent.stream(
    {"messages": [...]},
    stream_mode="updates"  # or "values", "debug"
):
    print(chunk)
```

### Asynchronous

```python
# Async single invocation
result = await agent.ainvoke(
    {"messages": [...]},
    config={"recursion_limit": 25}
)

# Async streaming
async for chunk in agent.astream(
    {"messages": [...]},
    stream_mode="updates"
):
    print(chunk)
```

### Stateful (with Checkpointer)

```python
agent = create_agent(
    model="openai:gpt-4o",
    tools=[...],
    checkpointer=checkpointer,  # Persists state to disk/db
)

# Resume from checkpoint
result = agent.invoke(
    {"messages": [...]},
    config={"configurable": {"thread_id": "user-123"}}
)
```

## Observability and Tracing

### Automatic Tracing to LangSmith

The agent automatically traces:
- Model invocations (input tokens, output tokens, latency)
- Middleware hooks (before_model, after_model, before_agent, after_agent)
- Interception handlers (wrap_model_call, wrap_tool_call)
- Tool executions (tool name, arguments, result, duration)
- State transitions (state deltas, messages added)
- Control flow (routing decisions, conditional edge decisions)

### Trace Policy

Middleware can configure trace visibility:

```python
class MyMiddleware(AgentMiddleware):
    trace_policy = TracePolicy.INTERNAL  # or EXTERNAL, ALWAYS
```

- `EXTERNAL`: Visible to end users (default for public tools)
- `INTERNAL`: Hidden from end users (defaults for internal tools)
- `ALWAYS`: Always visible (defaults for structured output)

### Debug Mode

Enable verbose logging for local development:

```python
agent = create_agent(
    model="openai:gpt-4o",
    tools=[...],
    debug=True  # Prints node execution, state changes, routing decisions
)
```

### Runtime Inspection

Middleware hooks receive a `Runtime[ContextT]` object for inspection:

```python
def before_model(self, state: AgentState, runtime: Runtime[ContextT]) -> dict | None:
    # Access runtime context
    context = runtime.context
    
    # Get state snapshots
    latest_state = runtime.state
    
    # Custom logging
    runtime.log(f"Before model invocation")
    
    return None  # No state updates
```

## Common Middleware Patterns

### Retry with Exponential Backoff

```python
class RetryMiddleware(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        for attempt in range(3):
            try:
                return handler(request)
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    raise
```

### Human-in-the-Loop Approval

```python
class ApprovalMiddleware(AgentMiddleware):
    def after_model(self, state, runtime):
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
            approved = input(f"Approve tools: {last_msg.tool_calls}?")
            if not approved:
                return {"jump_to": "end"}
        return None
```

### Tool Call Validation

```python
class ValidationMiddleware(AgentMiddleware):
    def wrap_tool_call(self, request, handler):
        # Validate before execution
        if request.tool_name == "dangerous_tool":
            if not request.arguments.get("safety_check"):
                raise ValueError("Safety check required")
        
        return handler(request)
```

### Request Transformation

```python
class TransformMiddleware(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        # Modify request
        new_request = request.override(
            system_message=SystemMessage(
                content="Always be concise"
            )
        )
        return handler(new_request)
```

## Implementation Details

### Model Response Handling

The model node handles three types of responses:

1. **AIMessage with tool_calls**: Routes to tools node (or terminates if `jump_to="end"`)
2. **AIMessage without tool_calls**: Terminates
3. **Provider strategy response**: Parses and returns structured_response

Invalid tool calls are patched before routing.

### Tool Node Dispatch

The tools node dispatches tool calls as independent tasks:

```python
# Each tool call runs as its own task via Send
for tool_call in pending_tool_calls:
    Send("tools", [tool_call])
```

This allows:
- Parallel execution of multiple tool calls
- Independent error handling per tool
- Interrupt handling at tool granularity

### Jump-To Resolution

Middleware `jump_to` directives are resolved at each routing point:

- `jump_to="model"` → routes to loop_entry_node (before_model or model)
- `jump_to="end"` → routes to exit_node (after_agent or END)
- `jump_to="tools"` → dispatches pending tool calls; if none, falls through to default routing

A tool call is pending when no ToolMessage answers it yet, allowing middleware to filter already-answered calls.

## Edge Cases and Gotchas

### Dynamic Tool Addition

If middleware adds tools via `wrap_model_call` without `wrap_tool_call`:
- If no `wrap_tool_call` defined: raises `ValueError` (DYNAMIC_TOOL_ERROR)
- **Solution**: either register tools upfront, implement `wrap_tool_call`, or use dict provider tools

### Structured Output with No Tools

If `response_format` is configured but no tools are provided:
- Agent creates a model-to-model loop (no tools node)
- Loops until structured response generated
- Uses `_make_model_to_model_edge` routing

### Middleware Async/Sync Mismatch

If middleware implements only async (e.g., `awrap_model_call`) but invoked synchronously:
- Raises `NotImplementedError`
- **Solution**: implement both sync and async methods

### Message Clearing

If middleware clears `state["messages"]`:
- Routing edges detect no AIMessage and exit loop
- State returned with empty messages
- **Prevention**: only clear if intentional termination desired

## Example: Weather Agent with Retry Middleware

```python
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_openai import ChatOpenAI
import anthropic_tools

def get_weather(location: str) -> str:
    """Get current weather for a location."""
    return f"Sunny, 72°F in {location}"

def get_forecast(location: str, days: int) -> str:
    """Get weather forecast."""
    return f"{days}-day forecast for {location}"

class RetryMiddleware(AgentMiddleware):
    """Retry model on specific errors up to 3 times."""
    
    def wrap_model_call(self, request, handler):
        for attempt in range(3):
            try:
                return handler(request)
            except Exception as e:
                if attempt < 2 and "rate_limit" in str(e).lower():
                    import time
                    time.sleep(2 ** attempt)
                else:
                    raise

agent = create_agent(
    model="openai:gpt-4o",
    tools=[get_weather, get_forecast],
    middleware=[RetryMiddleware()],
    system_prompt="You are a helpful weather assistant. Use available tools to get current weather and forecasts.",
)

# Invoke
result = agent.invoke({
    "messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]
})

# Stream
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Get me a 5-day forecast for Seattle"}]},
    stream_mode="updates"
):
    print(chunk)
```

## Summary

Agent execution in LangChain follows a structured, composable pattern:

1. **Initialization**: Factory builds StateGraph with middleware-driven node and edge construction
2. **Loop**: Model invokes → routes conditionally → tools execute → routes back or terminates
3. **Middleware**: First-registered becomes outermost layer; hooks compose automatically
4. **Termination**: Explicit routing (jump_to), tool return_direct, structured output, or no tool calls
5. **State**: Messages accumulate via add_messages reducer; jump_to ephemeral; structured_response optional
6. **Observability**: Automatic tracing to LangSmith, debug mode for development, runtime context for inspection

The architecture prioritizes extensibility, composability, and observability while maintaining a simple mental model for users: agents invoke models, execute tools, loop until done.
