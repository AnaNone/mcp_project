import json
from abc import ABC, abstractmethod
from dotenv import load_dotenv
from typing import List, Dict, Any
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import asyncio

load_dotenv()


class LLMAdapter(ABC):
    """Abstract base class for LLM provider adapters"""

    @abstractmethod
    def format_tools(self, mcp_tools: List) -> List[Dict]:
        """Convert MCP tools to provider-specific format"""
        pass

    @abstractmethod
    async def create_message(self, model: str, max_tokens: int, tools, messages) -> Any:
        """Call the LLM's API"""
        pass

    @abstractmethod
    def extract_text_response(self, response: Any) -> str | None:
        """Extract final text response if present"""
        pass

    @abstractmethod
    def extract_tool_calls(self, response: Any) -> List[Dict[str, Any]]:
        """Extract tool calls from response
        Returns: [{"name": str, "args": dict, "id": str}, ...]
        """
        pass

    @abstractmethod
    def format_tool_result(self, tool_id: str, result: Any) -> Dict:
        """Format tool result for next LLM call"""
        pass

    @abstractmethod
    def add_assistant_message(self, messages: List, response: Any):
        """Add assistant's response to message history"""
        pass

    @abstractmethod
    def add_tool_result_message(self, messages: List, tool_result: Any):
        """Add tool result message to message history"""
        pass


class AnthropicAdapter(LLMAdapter):
    # TODO: check the class implementation
    def __init__(self, client):
        self.client = client

    def format_tools(self, mcp_tools):
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.inputSchema,
            }
            for tool in mcp_tools
        ]

    async def create_message(self, model, max_tokens, tools, messages):
        return self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            tools=self.format_tools(tools),
            messages=messages,
        )

    def extract_text_response(self, response):
        if len(response.content) == 1 and response.content[0].type == "text":
            return response.content[0].text
        return None

    def extract_tool_calls(self, response):
        tool_calls = []
        for content in response.content:
            if content.type == "tool_use":
                tool_calls.append(
                    {
                        "name": content.name,
                        "args": content.input,  # Already a dict
                        "id": content.id,
                    }
                )
        return tool_calls

    def format_tool_result(self, tool_id, result):
        if isinstance(result, Exception):
            return {
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": [{"type": "text", "text": str(result)}],
                "is_error": True,
            }
        return {
            "type": "tool_result",
            "tool_use_id": tool_id,
            "content": result.content,
        }

    def add_assistant_message(self, messages, response):
        assistant_content = []
        for content in response.content:
            if content.type in ["text", "tool_use"]:
                assistant_content.append(content)
        messages.append({"role": "assistant", "content": assistant_content})

    def add_tool_result_message(self, messages, tool_result):
        messages.append({"role": "user", "content": [tool_result]})


class OpenAIAdapter(LLMAdapter):
    def __init__(self, client):
        self.client = client

    def format_tools(self, mcp_tools):
        return [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.inputSchema,
            }
            for tool in mcp_tools
        ]

    async def create_message(self, model, max_tokens, tools, messages):
        return await self.client.responses.create(
            model=model,
            tools=tools,
            input=messages,
            tool_choice="auto",
            # max_output_tokens=max_tokens
        )

    def extract_text_response(self, response):
        return getattr(response, "output_text", None)

    def extract_tool_calls(self, response):
        tool_calls = []
        for item in response.output:
            if item.type == "function_call":
                tool_calls.append(
                    {
                        "name": item.name,
                        "args": json.loads(item.arguments),  # Parse JSON string
                        "id": item.call_id,
                    }
                )
        return tool_calls

    def format_tool_result(self, tool_id, result):
        if isinstance(result, Exception):
            output_payload = json.dumps({"error": str(result)})
        else:
            output_payload = json.dumps(result.structuredContent["result"])
        return {
            "type": "function_call_output",
            "call_id": tool_id,
            "output": output_payload,
        }

    def add_assistant_message(self, messages, response):
        messages.extend(response.output)

    def add_tool_result_message(self, messages, tool_result):
        messages.append(tool_result)


class MCP_ChatBot:
    def __init__(self, provider="openai"):
        self.session: ClientSession = None
        self.available_tools: List[dict] = []

        # Initialize provider-specific adapter
        if provider == "anthropic":
            from anthropic import Anthropic

            self.adapter = AnthropicAdapter(Anthropic())
            self.model = "claude-3-7-sonnet-20250219"
        elif provider == "openai":
            from openai import AsyncOpenAI

            self.adapter = OpenAIAdapter(AsyncOpenAI())
            self.model = "gpt-5-nano"

    async def process_query(self, query):
        messages = [{"role": "user", "content": query}]

        response = await self.adapter.create_message(
            model=self.model,
            max_tokens=2024,
            tools=self.available_tools,
            messages=messages,
        )

        process_query = True
        while process_query:
            # Check for final text response
            text_response = self.adapter.extract_text_response(response)
            if text_response:
                print(text_response)
                process_query = False
                continue

            # Add assistant message to history
            self.adapter.add_assistant_message(messages, response)

            # Extract and process tool calls
            tool_calls = self.adapter.extract_tool_calls(response)
            if not tool_calls:
                process_query = False
                continue

            # Execute each tool call
            call_coroutines = []
            for tool_call in tool_calls:
                print(f"Calling tool {tool_call['name']} with args {tool_call['args']}")
                call_coroutines.append(
                    (
                        tool_call["id"],
                        self.session.call_tool(
                            tool_call["name"], arguments=tool_call["args"]
                        ),
                    )
                )

            if len(call_coroutines) == 1:
                tool_call_id, coro = call_coroutines[0]
                try:
                    result = await coro
                except Exception as e:
                    tool_result = self.adapter.format_tool_result(tool_call_id, e)
                else:
                    tool_result = self.adapter.format_tool_result(tool_call_id, result)
                self.adapter.add_tool_result_message(messages, tool_result)
            else:
                results = await asyncio.gather(
                    *(coro for _, coro in call_coroutines), return_exceptions=True
                )
                for (tool_call_id, _), result in zip(call_coroutines, results):
                    tool_result = self.adapter.format_tool_result(tool_call_id, result)
                    self.adapter.add_tool_result_message(messages, tool_result)

            # Get next response
            response = await self.adapter.create_message(
                model=self.model,
                max_tokens=2024,
                tools=self.available_tools,
                messages=messages,
            )

    async def chat_loop(self):
        """Run an interactive chat loop"""
        print("\nMCP Chatbot Started!")
        print("Type your queries or 'quit' to exit.")

        while True:
            try:
                query = input("\nQuery: ").strip()

                if query.lower() == "quit":
                    break

                await self.process_query(query)
                print("\n")

            except Exception as e:
                print(f"\nError: {str(e)}")

    async def connect_to_server_and_run(self):
        # Create server parameters for stdio connection
        server_params = StdioServerParameters(
            command="uv",  # Executable
            args=["run", "research_server.py"],  # Optional command line arguments
            env=None,  # Optional environment variables
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                self.session = session
                # Initialize the connection
                await session.initialize()

                # List available tools
                response = await session.list_tools()

                tools = response.tools
                print(
                    "\nConnected to server with tools:", [tool.name for tool in tools]
                )

                self.available_tools = self.adapter.format_tools(tools)

                await self.chat_loop()


async def main():
    chatbot = MCP_ChatBot()
    await chatbot.connect_to_server_and_run()


if __name__ == "__main__":
    asyncio.run(main())
