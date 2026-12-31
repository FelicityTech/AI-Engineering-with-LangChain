# LLM Tool Use with LangChain

## Tool Fundamentals

### Instructor Notes

**LLM Augmentation Challenges**

LLMs face three fundamental limitations when building AI applications:

1. **Knowledge**: Fixed knowledge cutoff and inability to access real-time or proprietary information
2. **Capabilities**: Struggle with precise mathematical calculations and cannot execute code
3. **Action**: Cannot interact with external systems or take actions in the real world

**Tool use** provides a systematic way to augment LLMs and overcome these constraints by enabling them to call external functions or services when needed.

**Tool Categories**

**Information Retrieval Tools**: Provide access to external knowledge sources and real-time data
- Web search for current events and recent information
- API calls for real-time data (weather, stock prices, exchange rates)
- SQL queries against proprietary databases
- Document search within knowledge bases or wikis
- Academic paper retrieval from research repositories

**Capability Extension Tools**: Perform specialized tasks that LLMs cannot reliably execute
- Mathematical computations and statistical analysis
- Data transformations and code execution
- Any specialized operation or task beyond text generation

**Action Execution Tools**: Enable interaction with external systems and real-world actions
- Communications (emails, SMS, Slack messages)
- Database operations (CRUD operations)
- Payment processing and workflow triggers
- File system operations and IoT device control

**RAG vs Tools Comparison**

**RAG limitations**:
- Only addresses knowledge gaps
- Assumes every input requires retrieval ("Automatic Retrieval")
- Rigid structure where retrieval always occurs

**Tools advantages**:
- Address all three LLM challenges (knowledge, capabilities, actions)
- Enable **dynamic retrieval** where LLM decides when augmentation is needed
- Support versatile conversations with selective tool use
- Allow LLM to choose specific sources and information based on context

**When to choose**: Use RAG when every user input is a question answerable by knowledge base retrieval. Use tools when you need the LLM to decide whether external information is needed and which specific sources to query.

**Tool Operation Pattern**

1. **Tool Guidance**: Prompt provides tool descriptions, arguments, output format, and usage guidance
2. **Tool Selection**: LLM analyzes input and context to decide whether and which tools to use
3. **Tool Call**: LLM sends structured instructions with tool name and arguments
4. **Execution**: System executes tool call and captures output
5. **Response Generation**: LLM incorporates tool output into final response

**Message Structure**:

- **AI Message**: Contains `content` (text) and `tool_calls` (array of tool objects)
- **Tool Message**: Contains `tool_call_id`, `content` (execution result), and `name`

**Tool Composition Patterns**

**Single Tool Call**: One tool called per interaction
- LLM decides whether to use tool, calls once, generates final response
- Simplest pattern for straightforward tasks

**Parallel Tool Calls**: Multiple tools called simultaneously
- Used when tool inputs are independent
- Results aggregated for comprehensive response
- Reduces overall latency

**Serial Tool Calls**: Tools chained together in sequence
- Output of one tool becomes input for another
- LLM orchestrates multiple calls to build up to final answer
- Enables progressive information building and decision-making

**Implementation Best Practices**

**Tool Schema Creation**:

```python
@tool
def search_products(query: str, max_results: int = 5) -> list:
    """Search for products in the catalog.
    
    Args:
        query: Search query string
        max_results: Maximum number of results to return
    """
    return results
```

**Tool Binding and Execution**:

```python
# Bind tools to LLM
llm_with_tools = llm.bind_tools(tools.values())

# Execute tool calls
response = llm_with_tools.invoke(messages)
if response.tool_calls:
    for tool_call in response.tool_calls:
        tool_message = tool.invoke(tool_call)
        messages.append(tool_message)
```

**Latency Considerations**: Tool use adds latency. Mitigate with thoughtful UX design, progress indicators, and judicious tool selection.
