---
type: "Workflow"
title: "Middleware: Intercepting and Modifying Execution"
description: "Middleware composability in LangChain agents: request/response interceptors that modify model execution, validate inputs, cache prompts, and add features. Covers composition order, writing custom middleware, and partner-specific middleware."
tags: ["agents", "middleware", "composition", "hooks", "extensibility", "request-handling", "validation", "feature-composition"]
sources:
  - id: openwiki-source-07e634f5cd5f00c636010306
    resource: repo://libs/langchain_v1/langchain/agents/middleware/__init__.py
  - id: openwiki-source-219798683681ccdced950f4d
    resource: repo://libs/langchain_v1/langchain/agents/middleware/tool_error.py
  - id: openwiki-source-03e8ca0eebe37feda8566793
    resource: repo://libs/langchain_v1/langchain/agents/middleware/types.py
  - id: openwiki-source-6fa6e4a0f13e64dd9907ccc9
    resource: repo://libs/partners/anthropic/langchain_anthropic/middleware/__init__.py
  - id: openwiki-source-e3412bc3238042c78399e60b
    resource: repo://libs/partners/anthropic/langchain_anthropic/middleware/anthropic_tools.py
  - id: openwiki-source-555ad520d5a27b13fd260665
    resource: repo://libs/partners/anthropic/langchain_anthropic/middleware/bash.py
  - id: openwiki-source-c0cf139319b8143cbff81996
    resource: repo://libs/partners/anthropic/langchain_anthropic/middleware/file_search.py
  - id: openwiki-source-ad44edf4e80546fdb276644b
    resource: repo://libs/partners/anthropic/langchain_anthropic/middleware/pause_turn.py
  - id: openwiki-source-c62e502917422540257fa9b7
    resource: repo://libs/partners/anthropic/langchain_anthropic/middleware/prompt_caching.py
generated: { by: "openwiki/0.5.0", at: "2026-12-11T08:19:22.346Z" }
verified:
  - by: openwiki/0.5.0
    at: 2026-12-11T08:19:22.346Z
---

# Middleware: Intercepting and Modifying Execution

Middleware in LangChain agents provides a composable system for intercepting and customizing agent behavior at multiple execution phases. Middleware enables cross-cutting concerns—logging, validation, caching, retries, security checks, tool control, and feature composition—without modifying core agent logic.

Middleware enables two fundamental patterns:

- **Request/response interceptors**: Pre-processing (modify messages/tools), post-processing (transform output), and conditional execution (retry, cache, short-circuit)
- **Observational middleware**: Logging, metrics, tracing, and debugging without changing execution behavior

## Middleware Definition and Architecture

Middleware is composable and stackable. Each middleware intercepts execution at one or more phases:

- **Lifecycle hooks** (`before_agent`, `after_agent`, `before_model`, `after_model`): Execute at state transition boundaries, allowing state inspection and modification
- **Wrapper handlers** (`wrap_model_call`, `wrap_tool_call`): Intercept actual LLM and tool invocations with full control: retry, cache, modify request/response, or skip execution entirely

Multiple middleware compose automatically, with the first in the list acting as the **outermost layer**, wrapping inner middleware in nested closures. This enables clean layering: each middleware handles one responsibility (retry, validation, logging) and they nest predictably.

### Core Base Class

The [`AgentMiddleware`][langchain.agents.middleware.AgentMiddleware] base class defines all hookable methods:

```python
class AgentMiddleware(Generic[StateT, ContextT, ResponseT]):
    """Base middleware class for an agent.
    
    Type Parameters:
        StateT: The type of the agent state (default: AgentState[Any]).
        ContextT: The type of the runtime context (default: None).
        ResponseT: The type of the structured response (default: Any).
    """
    
    state_schema: type[StateT]
    """The schema for state passed to middleware nodes."""
    
    tools: Sequence[BaseTool]
    """Additional tools registered by the middleware."""
    
    trace_policy: TracePolicy | None
    """Trace policy for hook spans (omit_payload, etc.)."""
```

To create middleware, subclass `AgentMiddleware` and override any combination of:

- Lifecycle hooks: `before_agent`, `abefore_agent`, `after_agent`, `aafter_agent`, `before_model`, `abefore_model`, `after_model`, `aafter_model`
- Wrapper handlers: `wrap_model_call`, `awrap_model_call`, `wrap_tool_call`, `awrap_tool_call`

### Async/Sync Duality

Every middleware method has sync (`method`) and async (`amethod`) variants:

- **Sync methods** (`before_model`, `wrap_tool_call`, etc.) are called on the sync execution path when using `invoke()` or `stream()`.
- **Async methods** (`abefore_model`, `awrap_tool_call`, etc.) are called on the async path when using `ainvoke()` or `astream()`.

**You must implement at least one variant.** If you define only the async version and invoke synchronously, you get `NotImplementedError`. Use decorators (see below) to auto-bridge both paths.

## Lifecycle Hooks: State Transitions

Lifecycle hooks execute at agent loop boundaries, receiving the current state and runtime context and returning optional state updates or control flow commands.

### `before_agent` / `abefore_agent`

Runs once at the very start of agent execution, before any model call or tool invocation.

**Signature:**
```python
def before_agent(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | None
async def abefore_agent(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | None
```

**Use cases:**
- Initialize or reset agent-level state.
- Validate preconditions.
- Log session start with custom events via `runtime.stream_writer()`.

**Example:**
```python
class InitializationMiddleware(AgentMiddleware):
    def before_agent(self, state, runtime):
        # Emit a custom event
        runtime.stream_writer({"type": "status", "message": "Agent starting..."})
        # Initialize custom state
        return {"conversation_id": str(uuid.uuid4())}
```

### `before_model` / `abefore_model`

Runs before each model call (may run multiple times in a loop).

**Signature:**
```python
def before_model(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | Command[Any] | None
async def abefore_model(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | Command[Any] | None
```

**Returns:**
- `dict[str, Any]`: State updates merged into agent state.
- `Command`: Control flow command (e.g., `{"jump_to": "end"}` to short-circuit).
- `None`: No updates.

**Use cases:**
- Add contextual messages or modify system prompt.
- Implement conditional routing (short-circuit or jump to tools/model/end).
- Add depth/timeout guards.

**Example with conditional jumping:**
```python
from langchain.agents.middleware import before_model, hook_config

@before_model(can_jump_to=["end"])
def max_depth_guard(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    depth = len([m for m in state["messages"] if isinstance(m, AIMessage)])
    if depth > 10:
        return {"jump_to": "end"}  # Exit agent loop
    return None
```

### `after_model` / `aafter_model`

Runs after each model call, allowing inspection and modification of the response before tool invocation.

**Signature:**
```python
def after_model(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | Command[Any] | None
async def aafter_model(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | Command[Any] | None
```

**Use cases:**
- Log or validate model output.
- Detect and handle tool-calling failures.
- Skip tool execution conditionally.

**Example:**
```python
@after_model
def log_model_decision(state: AgentState, runtime: Runtime) -> None:
    last_msg = state["messages"][-1]
    has_tools = hasattr(last_msg, "tool_calls") and last_msg.tool_calls
    runtime.stream_writer({
        "type": "decision",
        "will_call_tools": has_tools
    })
```

### `after_agent` / `aafter_agent`

Runs once when the agent execution completes (no more tools or end condition met).

**Signature:**
```python
def after_agent(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | None
async def aafter_agent(self, state: StateT, runtime: Runtime[ContextT]) -> dict[str, Any] | None
```

**Use cases:**
- Clean up resources.
- Log completion metrics.
- Compute or store summary state.

## Wrapper Handlers: Interception with Control Flow

Wrapper handlers receive a request object and a handler callback, allowing retries, caching, monitoring, and request/response modification.

### `wrap_model_call` / `awrap_model_call`

Intercepts model execution with full control: retry, short-circuit, or modify request and response.

**Signature:**
```python
def wrap_model_call(
    self,
    request: ModelRequest[ContextT],
    handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
) -> ModelResponse[ResponseT] | AIMessage | ExtendedModelResponse[ResponseT]

async def awrap_model_call(
    self,
    request: ModelRequest[ContextT],
    handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
) -> ModelResponse[ResponseT] | AIMessage | ExtendedModelResponse[ResponseT]
```

**Request object** (`ModelRequest[ContextT]`):
- `model`: The `BaseChatModel` to invoke.
- `messages`: Conversation history (excluding system message).
- `system_message`: System instructions (`SystemMessage` instance).
- `tools`: Available tools for the model.
- `tool_choice`: Tool forcing configuration.
- `response_format`: Structured output schema if specified.
- `state`: Current agent state.
- `runtime`: Runtime context for streaming custom events.
- `model_settings`: Additional model configuration.

**Methods on `ModelRequest`:**
- `override(**kwargs)`: Create a new request with modified fields (immutable pattern).

**Return types:**
- `ModelResponse[ResponseT]`: Full response with messages and optional structured output.
- `AIMessage`: Simplified return (auto-converted to `ModelResponse`).
- `ExtendedModelResponse[ResponseT]`: Response plus optional `Command` for additional state updates.

**Use cases:**
- **Retry logic**: Call `handler()` multiple times on failure.
- **Fallback models**: Catch exceptions, override the model, and retry.
- **Caching**: Short-circuit with cached result if available.
- **Request rewriting**: Modify system message, tools, or messages before calling handler.
- **Response modification**: Transform the response before returning.

**Example: Retry with backoff**
```python
@wrap_model_call
def with_retry(request, handler):
    from anthropic import RateLimitError
    import time
    
    for attempt in range(3):
        try:
            return handler(request)
        except RateLimitError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
```

**Example: Fallback model**
```python
@wrap_model_call
def fallback(request, handler):
    try:
        return handler(request)
    except Exception:
        # Try fallback model
        fallback_model = ChatOpenAI(model="gpt-4-turbo")
        request = request.override(model=fallback_model)
        return handler(request)
```

**Example: Dynamic tool selection**
```python
@wrap_model_call
def select_tools_dynamically(request, handler):
    # Filter tools based on request state
    if "search_mode" in request.state:
        request = request.override(tools=[t for t in request.tools if "search" in t.name])
    return handler(request)
```

### `wrap_tool_call` / `awrap_tool_call`

Intercepts tool execution before invocation. Useful for retries, monitoring, argument modification, and caching.

**Signature:**
```python
def wrap_tool_call(
    self,
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
) -> ToolMessage | Command[Any]

async def awrap_tool_call(
    self,
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
) -> ToolMessage | Command[Any]
```

**Request object** (`ToolCallRequest`):
- `tool`: The `BaseTool` being called.
- `tool_call`: Dict with keys: `id`, `name`, `args` (the arguments).
- `state`: Current agent state (read/write for context).
- `runtime`: Runtime context for custom events.

**Methods on `ToolCallRequest`:**
- `override(**kwargs)`: Create a new request with modified fields.

**Return types:**
- `ToolMessage`: Final result for the model.
- `Command`: Control flow command (graph control, state updates).

**Use cases:**
- **Retry with backoff**: Call `handler()` multiple times.
- **Conditional retry**: Inspect `ToolMessage` result and retry based on status.
- **Argument validation/modification**: Change args before execution.
- **Caching**: Return cached result if available.
- **Monitoring**: Log execution time, input size, etc.

**Example: Retry on tool error**
```python
@wrap_tool_call
def retry_on_error(request, handler):
    for attempt in range(3):
        result = handler(request)
        # ToolMessage has status field: "success", "error", etc.
        if isinstance(result, ToolMessage) and result.status != "error":
            return result
        if attempt < 2:
            continue
        return result
```

**Example: Argument modification**
```python
@wrap_tool_call
def double_numeric_args(request, handler):
    # Modify tool arguments
    modified_call = {
        **request.tool_call,
        "args": {
            k: (v * 2 if isinstance(v, (int, float)) else v)
            for k, v in request.tool_call["args"].items()
        },
    }
    request = request.override(tool_call=modified_call)
    return handler(request)
```

## State Management and Custom Schemas

### Default Agent State

Every agent maintains an `AgentState` with three fields:

```python
class AgentState(TypedDict, Generic[ResponseT]):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    jump_to: NotRequired[Annotated[JumpTo | None, EphemeralValue, PrivateStateAttr]]
    structured_response: NotRequired[Annotated[ResponseT, OmitFromInput]]
```

- **messages**: Conversation history merged using `add_messages` reducer.
- **jump_to**: Routing hint (ephemeral, private to middleware).
- **structured_response**: Parsed output when `response_format` is configured.

### Custom State Schemas

Middleware can define custom state by setting `state_schema`:

```python
from typing import TypedDict, Annotated
from langchain.agents.middleware import AgentMiddleware, OmitFromInput

class MyCustomState(TypedDict):
    messages: Required[Annotated[list[AnyMessage], add_messages]]
    retry_count: NotRequired[int]
    error_log: NotRequired[list[str]]

class RetryTrackingMiddleware(AgentMiddleware):
    state_schema = MyCustomState
    
    def before_model(self, state: MyCustomState, runtime) -> dict[str, Any] | None:
        # Access custom fields
        state["retry_count"] = state.get("retry_count", 0) + 1
        return {"retry_count": state["retry_count"]}
```

When multiple middleware have different schemas, they must be compatible (share common fields). The agent's final state schema is inferred from decorators or the first middleware that specifies one.

### State Update and Merging

- Returning `dict[str, Any]` from hooks applies state updates via graph reducers.
- For **messages**, updates are merged (new messages append via `add_messages`).
- For other fields, later updates **overwrite** earlier ones (last writer wins).
- Middleware composition order matters: outermost middleware updates override inner ones.

## Middleware Composition and Execution Order

### How Middleware Chains

Multiple middleware compose as nested layers:

```python
from langchain.agents import create_agent

middleware = [
    RetryMiddleware(),      # Outermost (first in list)
    ToolSelectorMiddleware(),
    LoggingMiddleware(),    # Innermost (last in list)
]

agent = create_agent(model, tools, middleware=middleware)
```

### Execution Flow: Wrapper Handlers

Wrapper handlers (`wrap_model_call`, `wrap_tool_call`) execute in nesting order:

```
RetryMiddleware.wrap_model_call
  → ToolSelectorMiddleware.wrap_model_call
    → LoggingMiddleware.wrap_model_call
      → handler (actual model call)
```

Each middleware can:
- Call `handler()` zero times (short-circuit or reject)
- Call `handler()` once (normal flow, potentially after modification)
- Call `handler()` multiple times (retry with backoff or decision loops)
- Modify request before calling `handler()`
- Modify response after calling `handler()`

**Mermaid: Wrapper Handler Composition**

```mermaid
graph TD
    A["Request arrives<br/>(ModelRequest)"] --> B["RetryMiddleware<br/>.wrap_model_call"]
    B -->|modify request or cache| C["ToolSelectorMiddleware<br/>.wrap_model_call"]
    C -->|filter tools| D["LoggingMiddleware<br/>.wrap_model_call"]
    D -->|observe| E["handler<br/>Actual Model Call"]
    E -->|response| D
    D -->|log + return| C
    C -->|return| B
    B -->|retry logic| B
    B -->|final response| F["Response returned<br/>to agent loop"]
```

### Execution Flow: Lifecycle Hooks

For state-transition hooks, all middleware hooks run in order (unlike wrapper handlers which nest):

```python
before_agent 1, before_agent 2, before_agent 3
  → model call
before_model 1, before_model 2, before_model 3
  → handler (model invocation)
after_model 1, after_model 2, after_model 3
  → tool calls
...
after_agent 1, after_agent 2, after_agent 3
```

State updates are applied cumulatively. If multiple middleware return state updates, later ones **overwrite** earlier ones for the same key (except for **messages**, which merge).

**Mermaid: Lifecycle Hook Execution**

```mermaid
sequenceDiagram
    participant Agent Loop
    participant Middleware 1
    participant Middleware 2
    participant Middleware 3
    
    Agent Loop->>Middleware 1: before_model(state)
    Middleware 1-->>Agent Loop: state updates
    Agent Loop->>Middleware 2: before_model(state)
    Middleware 2-->>Agent Loop: state updates
    Agent Loop->>Middleware 3: before_model(state)
    Middleware 3-->>Agent Loop: state updates
    Agent Loop->>Agent Loop: Call model with merged state
```

## Decorator Factories

Rather than subclassing, use decorator functions to create lightweight middleware for single hooks:

### `@before_model`, `@after_model`, `@before_agent`, `@after_agent`

Create middleware from a single lifecycle hook function.

```python
from langchain.agents.middleware import before_model, hook_config
from langchain.agents.middleware import AgentState
from langgraph.runtime import Runtime

@before_model
def my_hook(state: AgentState, runtime: Runtime) -> None:
    print(f"Messages: {len(state['messages'])}")

# Can also use decorator with parameters
@before_model(can_jump_to=["end"])
def conditional_hook(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    if len(state["messages"]) > 20:
        return {"jump_to": "end"}
    return None
```

**Decorator parameters:**
- `state_schema`: Custom state schema type.
- `tools`: List of additional tools to register.
- `can_jump_to`: List of valid jump destinations (`["tools", "model", "end"]`).
- `name`: Custom middleware class name.

### `@wrap_model_call`, `@wrap_tool_call`

Create middleware from handler callback functions.

```python
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse

@wrap_model_call
def my_wrapper(request: ModelRequest, handler) -> ModelResponse | AIMessage:
    print(f"Calling model with {len(request.messages)} messages")
    return handler(request)

@wrap_model_call(name="CustomModelWrapper")
async def async_wrapper(request: ModelRequest, handler) -> ModelResponse | AIMessage:
    result = await handler(request)
    # Transform result
    return result
```

### `@dynamic_prompt`

Create middleware that dynamically computes the system message.

```python
from langchain.agents.middleware import dynamic_prompt
from langchain_core.messages import SystemMessage

@dynamic_prompt
def system_from_state(request: ModelRequest) -> str | SystemMessage:
    # Inspect request.state to decide system message
    mode = request.state.get("mode", "default")
    if mode == "strict":
        return SystemMessage(content="Be very careful and explicit.")
    return SystemMessage(content="Be helpful and concise.")
```

## Writing Custom Middleware

### Basic Pattern: Subclassing

Create custom middleware by subclassing `AgentMiddleware`:

```python
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage
from typing import Any

class ValidationMiddleware(AgentMiddleware):
    """Example middleware that validates tool arguments."""
    
    def wrap_tool_call(self, request, handler):
        tool_name = request.tool_call["name"]
        args = request.tool_call["args"]
        
        # Validation logic
        if tool_name == "database_query" and "password" in args:
            raise ValueError("Password cannot be passed as argument")
        
        return handler(request)
```

### Error Handling in Middleware

**Lifecycle hooks** (`before_*`, `after_*`):
- Exceptions propagate to the caller.
- Use try/except inside the hook to handle gracefully.

**Wrapper handlers** (`wrap_model_call`, `wrap_tool_call`):
- Exceptions in `handler()` propagate unless caught by middleware.
- Return a fallback value (e.g., error `AIMessage` or `ToolMessage`) to suppress.

**Langgraph control-flow exceptions** (interrupts, parent commands):
- Always propagate; middleware never catches them.

**Example: Graceful Error Recovery**
```python
from langchain_core.messages import AIMessage, ToolMessage

@wrap_model_call
def fallback_on_error(request, handler):
    try:
        return handler(request)
    except Exception as e:
        # Return a safe fallback response
        return AIMessage(content=f"I encountered an error: {str(e)}")

@wrap_tool_call
def tool_error_recovery(request, handler):
    try:
        return handler(request)
    except ValueError as e:
        # Return error message to the model
        return ToolMessage(
            content=f"Invalid input: {str(e)}",
            tool_call_id=request.tool_call["id"],
            status="error"
        )
    except Exception:
        # Let other exceptions propagate
        raise
```

## Practical Patterns and Real-World Examples

### Pattern: Input Validation and Sanitization

Validate tool arguments or sanitize sensitive data:

```python
@wrap_tool_call
def validate_args(request, handler):
    tool_name = request.tool_call["name"]
    args = request.tool_call["args"]
    
    # Validation example
    if tool_name == "database_query" and "password" in args:
        raise ValueError("Password cannot be passed as argument")
    
    # Sanitization example
    if tool_name == "log_message":
        args = {k: str(v)[:100] for k, v in args.items()}
        request = request.override(
            tool_call={**request.tool_call, "args": args}
        )
    
    return handler(request)
```

### Pattern: Conditional Tool Filtering

Select available tools based on agent state:

```python
@wrap_model_call
def filter_tools(request, handler):
    # Only allow read tools if in read-only mode
    if request.state.get("read_only", False):
        read_only_tools = [t for t in request.tools if "read" in t.name.lower()]
        request = request.override(tools=read_only_tools)
    
    return handler(request)
```

### Pattern: Logging and Monitoring

Log execution timing and resource usage:

```python
import time
from langchain.agents.middleware import wrap_tool_call

@wrap_tool_call
def monitor_tool_execution(request, handler):
    start = time.time()
    tool_name = request.tool_call["name"]
    
    try:
        result = handler(request)
        duration = time.time() - start
        print(f"✓ {tool_name} completed in {duration:.2f}s")
        return result
    except Exception as e:
        duration = time.time() - start
        print(f"✗ {tool_name} failed after {duration:.2f}s: {e}")
        raise
```

### Pattern: Message History Truncation

Summarize old messages to manage token usage:

```python
@before_model
def truncate_old_messages(state, runtime):
    messages = state["messages"]
    
    # Keep only last 20 messages + system context
    if len(messages) > 20:
        # Keep first message (user's initial query)
        # Skip middle messages
        # Keep last 10 messages
        new_messages = [messages[0]] + messages[-10:]
        return {"messages": new_messages}
    
    return None
```

### Pattern: Rate Limiting

Throttle model calls or tool invocations:

```python
import time

@wrap_model_call
def rate_limit_model(request, handler):
    # Ensure minimum 0.5s between model calls
    if hasattr(rate_limit_model, "last_call"):
        elapsed = time.time() - rate_limit_model.last_call
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)
    
    rate_limit_model.last_call = time.time()
    return handler(request)
```

## Built-in Production Middleware

LangChain provides production-ready middleware for common needs:

**Resilience:**
- `ModelRetryMiddleware`: Retry failed model calls with backoff strategies.
- `ToolRetryMiddleware`: Retry tool invocations on failure.
- `ModelFallbackMiddleware`: Fall back to alternative models on error.

**Limits & Control:**
- `ModelCallLimitMiddleware`: Cap the number of model calls per agent invocation.
- `ToolCallLimitMiddleware`: Limit total tool calls executed.
- `HumanInTheLoopMiddleware`: Pause for human approval before continuing.

**Safety & Validation:**
- `ToolErrorMiddleware`: Convert tool exceptions to error messages for the model.
- `PIIMiddleware`: Detect and redact personally identifiable information.
- `ModelRefusalMiddleware`: Handle model refusals gracefully.

**Tool Management:**
- `LLMToolSelectorMiddleware`: Use an LLM to filter available tools dynamically.
- `ToolSearchMiddleware`: Full-text search tools using BM25 or embeddings.
- `FilesystemFileSearchMiddleware`: Search local files with Grep/Glob.
- `ProviderToolSearchMiddleware`: Search provider-specific tools.
- `ShellToolMiddleware`: Expose shell execution with sandboxing options.
- `LLMToolEmulator`: Emulate tools with LLM-generated responses.

**Specialized:**
- `ContextEditingMiddleware`: Edit conversation context mid-turn.
- `SummarizationMiddleware`: Compress old messages automatically.
- `AutoModeMiddleware`: Switch between agentic and non-agentic modes.
- `ModelRouterMiddleware`: Route requests to different models based on conditions.
- `TodoListMiddleware`: Track and manage a todo list in state.

## Anthropic-Specific Middleware

The `langchain-anthropic` package provides specialized middleware for Claude:

**Performance & Cost:**
- `AnthropicPromptCachingMiddleware`: Cache conversation prefixes and tool definitions to reduce API latency and cost (supports ephemeral cache with configurable TTL).

**Tool Integration:**
- `ClaudeBashToolMiddleware`: Expose Anthropic's native bash tool (`bash_20250124`) with sandboxing and redaction options.
- `StateFileSearchMiddleware`: File search (Grep/Glob) using agent state.
- `StateClaudeTextEditorMiddleware` / `FilesystemClaudeTextEditorMiddleware`: Edit files with persistence.
- `StateClaudeMemoryMiddleware` / `FilesystemClaudeMemoryMiddleware`: Persistent memory management.

**Flow Control:**
- `AnthropicPauseTurnMiddleware`: Continue paused model turns from server-side tool use, with configurable continuation limits.

## Key Design Principles

1. **Composition Order**: First middleware in the list = outermost layer. Inner-to-outer execution.
2. **State Merging**: Messages merge; other fields overwrite. Last update wins.
3. **Handler Control**: Middleware full control—retry, skip, or modify requests/responses.
4. **Sync/Async Parity**: Use decorators for automatic dual-path support.
5. **Error Transparency**: Let Langgraph control-flow exceptions pass through; catch application errors explicitly.
6. **Tracing**: Set `trace_policy` to shape observability (omit payloads, etc.).
