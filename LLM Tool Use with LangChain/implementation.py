# Implementation Best Practices

# Tool Schema Creation:

@tool
def search_products(query: str, max_results: int = 5) -> list:
    """Search for products in the catalog.

    Args:
        query: Search query string
        max_results: Maximum number of results to return
    """
    return results
# Tool Binding and Execution:
# Bind tools to LLM
llm_with_tools = llm.bind_tools(tools.values())

# Execute tool calls
response = llm_with_tools.invoke(messages)
if response.tool_calls:
    for tool_call in response.tool_calls:
        tool_message = tool.invoke(tool_call)
        messages.append(tool_message)
