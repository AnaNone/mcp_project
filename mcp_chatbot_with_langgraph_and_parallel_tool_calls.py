from pathlib import Path
from dotenv import load_dotenv
from mcp import StdioServerParameters, ClientSession
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AnyMessage
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict, Annotated
from typing import Literal
import operator
import asyncio
import time

load_dotenv()


# Step 1: Define State
class MessagesState(TypedDict):
    """State that tracks messages and LLM call count"""

    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int


class MCP_ChatBot:
    """
    MCP Chatbot using explicit LangGraph nodes and edges.
    Supports multiple providers: anthropic, openai, google, etc.
    """

    def __init__(self, provider: str = "openai", model: str = None):
        """
        Initialize the chatbot with a specific LLM provider.

        Args:
            provider: LLM provider name (anthropic, openai, google, etc.)
            model: Specific model to use (optional, uses default for provider)
        """
        self.provider = provider

        # Set default models for each provider if not specified
        if model is None:
            default_models = {
                "anthropic": "claude-3-7-sonnet-20250219",
                "openai": "gpt-5-nano",
                "google": "gemini-2.0-flash-exp",
            }
            model = default_models.get(provider, "gpt-5-nano")

        # Initialize the LLM using LangChain's unified interface
        self.model = init_chat_model(f"{provider}:{model}", temperature=0.2)

        # Will be set when tools are loaded
        self.model_with_tools = None
        self.tools_by_name = {}
        self.agent = None

    # Step 2: Define LLM Node
    async def llm_call(self, state: MessagesState) -> dict:
        """
        LLM node: Decides whether to call a tool or provide final answer.

        This is the "reasoning" part of ReAct - the LLM analyzes the
        conversation and decides what to do next.
        """
        print(f"\n[LLM Call #{state.get('llm_calls', 0) + 1}] Thinking...")

        response = await self.model_with_tools.ainvoke(
            [
                SystemMessage(
                    content="You are a helpful research assistant. Use the available tools to search for papers and extract information when needed."
                )
            ]
            + state["messages"]
        )

        # Debug: Show what the LLM decided
        if response.tool_calls:
            print(
                f"[LLM Decision] Calling tool(s): {[tc['name'] for tc in response.tool_calls]}"
            )
        else:
            print("[LLM Decision] Providing final answer")

        return {"messages": [response], "llm_calls": state.get("llm_calls", 0) + 1}

    # Step 3: Define Tool Node (with parallel execution)
    async def tool_node(self, state: MessagesState) -> dict:
        """
        Tool node: Executes the tool(s) that the LLM requested.

        This is the "action" part of ReAct - actually performing the
        operations the LLM decided on.

        Optimization: If multiple tools are requested, execute them in parallel.
        If only one tool, just await it directly (no need for gather overhead).
        """
        last_message = state["messages"][-1]
        tool_calls = last_message.tool_calls

        if not tool_calls:
            return {"messages": []}

        start_time = time.time()

        async def execute_tool(tool_call):
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            tool_start = time.time()
            print(f"  → Starting {tool_name}({tool_args})")

            try:
                tool = self.tools_by_name[tool_name]
                observation = await tool.ainvoke(tool_args)
                tool_elapsed = time.time() - tool_start

                print(f"  ✓ Completed {tool_name} (took {tool_elapsed:.2f}s)")

                return ToolMessage(content=str(observation), tool_call_id=tool_id)
            except Exception as e:
                tool_elapsed = time.time() - tool_start

                print(f"  ✗ Failed {tool_name}: {str(e)} (took {tool_elapsed:.2f}s)")

                return ToolMessage(
                    content=f"Error: {str(e)}", tool_call_id=tool_id, status="error"
                )

        # Single tool call - execute directly
        if len(tool_calls) == 1:
            result = await execute_tool(tool_calls[0])
            return {"messages": [result]}

        # Multiple tool calls - execute in parallel
        print(f"[Parallel Execution] Running {len(tool_calls)} tools in parallel...")

        # Execute all tools in parallel
        results = await asyncio.gather(
            *(execute_tool(tc) for tc in tool_calls),
            return_exceptions=False,  # We handle exceptions inside execute_tool
        )

        total_elapsed = time.time() - start_time
        print(
            f"[Parallel Execution] All {len(results)} tools completed in {total_elapsed:.2f}s total"
        )

        return {"messages": list(results)}

    # Step 4: Define Conditional Edge Logic
    @staticmethod
    def should_continue(state: MessagesState) -> Literal["tool_node", END]:
        """
        Router function: Decides if we should continue to tools or end.

        This determines the flow of the agent:
        - If LLM made tool calls → go to tool_node
        - If no tool calls → END (we have final answer)
        """
        messages = state["messages"]
        last_message = messages[-1]

        # If the LLM makes a tool call, then perform an action
        if last_message.tool_calls:
            return "tool_node"

        # Otherwise, we stop (reply to the user)
        return END

    # Step 5: Build the Agent Graph
    def build_agent(self, tools: list):
        """
        Construct the agent graph explicitly using LangGraph primitives.

        Graph structure:
        START → llm_call → [conditional] → tool_node → llm_call
                              ↓
                             END
        """
        # Store tools for later use
        self.tools_by_name = {tool.name: tool for tool in tools}

        # Bind tools to the model
        self.model_with_tools = self.model.bind_tools(tools)

        # Create the state graph
        agent_builder = StateGraph(MessagesState)

        # Add nodes to the graph
        agent_builder.add_node("llm_call", self.llm_call)
        agent_builder.add_node("tool_node", self.tool_node)

        # Add edges to connect nodes
        # 1. Start with LLM call
        agent_builder.add_edge(START, "llm_call")

        # 2. After LLM call, conditionally route to tool or end
        agent_builder.add_conditional_edges(
            "llm_call",  # From this node
            self.should_continue,  # Use this function to decide
            ["tool_node", END],  # Possible destinations
        )

        # 3. After tool execution, always go back to LLM
        agent_builder.add_edge("tool_node", "llm_call")

        # Compile the graph into an executable agent
        self.agent = agent_builder.compile()

        graph_png = self.agent.get_graph(xray=True).draw_mermaid_png()
        output_path = Path("agent_graph.png")
        output_path.write_bytes(graph_png)
        print(f"[Graph Saved] {output_path.resolve()}")

        # print("\n[Agent Built] Graph structure:")
        # print("  START → llm_call → [?] → tool_node → llm_call")
        # print("                      ↓")
        # print("                     END")

    async def process_query(self, query: str):
        """
        Process a query by invoking the agent graph.
        """
        if self.agent is None:
            print("Error: Agent not initialized. Connect to server first.")
            return

        try:
            # Invoke the agent with initial message
            result = await self.agent.ainvoke(
                {"messages": [HumanMessage(content=query)], "llm_calls": 0}
            )

            # Print execution summary
            print(f"\n{'=' * 60}")
            print(f"[Summary] Total LLM calls: {result.get('llm_calls', 0)}")
            print(f"{'=' * 60}")

            # Extract and print the final answer
            final_message = result["messages"][-1]
            print("\n[Final Answer]")
            # final_message.pretty_print()
            print(f"\n{'-' * 20}")
            if hasattr(final_message, "content"):
                print(final_message.content)
            else:
                print(final_message)

        except Exception as e:
            print(f"Error processing query: {str(e)}")
            import traceback

            traceback.print_exc()

    async def chat_loop(self):
        """Run an interactive chat loop"""
        print(f"\n{'=' * 60}")
        print("MCP Chatbot Started!")
        print(f"Provider: {self.provider}")
        print("Type your queries or 'quit' to exit.")
        print(f"{'=' * 60}")

        while True:
            try:
                query = input("\nQuery: ").strip()

                if query.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break

                if not query:
                    continue

                await self.process_query(query)

            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except Exception as e:
                print(f"\nError: {str(e)}")
                break

    async def connect_to_server_and_run(self):
        """
        Connect to the MCP server, load tools, build the agent graph,
        and start the chat loop.
        """
        # Create server parameters for stdio connection
        server_params = StdioServerParameters(
            command="uv",
            args=["run", "research_server.py"],
            env=None,
        )

        print("Connecting to MCP server...")

        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                # Initialize the connection
                await session.initialize()

                # Load MCP tools and convert them to LangChain tools
                tools = await load_mcp_tools(session)

                print(f"Connected! Available tools: {[tool.name for tool in tools]}")

                # Build the agent graph with the loaded tools
                self.build_agent(tools)

                # Start the chat loop
                await self.chat_loop()


async def main():
    """
    Main entry point. You can easily switch providers here.

    Example queries that trigger parallel tool execution:

    1. "Search for papers about MCP"
       → May trigger: search_papers("MCP") + parallel extract_info() calls

    2a. "Get information about paper 2508.14704v1"
       → May trigger a single tool query:  extract_info()

    2b. "Get information about paper 123.456"
       → May trigger:  extract_info() + search_papers() without results

    3. "Search for papers on two different topics in parallel: quantum computing and machine learning"
       → May trigger: parallel search_papers("quantum computing") and search_papers("machine learning") + multiple parallel extract_info()

    4. "Get details for papers 2211.02350v1, 2403.02240v5, and 2506.15909v1"
       → May trigger: extract_info() called 3 times in parallel
    """
    # Choose your provider and model
    # Options: 'anthropic', 'openai', 'google', etc.

    # Example 1: Use Claude (Anthropic)
    # chatbot = MCP_ChatBot(provider='anthropic', model='claude-3-7-sonnet-20250219')

    # Example 2: Use GPT-4 (OpenAI) - uncomment to use
    chatbot = MCP_ChatBot(provider="openai", model="gpt-5-nano")

    # Example 3: Use Gemini (Google) - uncomment to use
    # chatbot = MCP_ChatBot(provider='google', model='gemini-2.0-flash-exp')

    await chatbot.connect_to_server_and_run()


if __name__ == "__main__":
    asyncio.run(main())
