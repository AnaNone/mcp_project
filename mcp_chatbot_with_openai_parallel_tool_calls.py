import json
from dotenv import load_dotenv
from openai import AsyncOpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from typing import List
import asyncio
import nest_asyncio
import time

nest_asyncio.apply()

load_dotenv()


class MCP_ChatBot:
    def __init__(self):
        # Initialize session and client objects
        self.session: ClientSession = None
        self.openai = AsyncOpenAI()
        self.available_tools: List[dict] = []

    async def process_query(self, query):
        # Create a running input list we will add to over time
        input_list = [{"role": "user", "content": query}]
        response = await self.openai.responses.create(
            model="gpt-5-nano",
            tools=self.available_tools,
            input=input_list,
            tool_choice="auto",
        )

        process_query = True
        while process_query:
            # no function calls -> stop
            if getattr(response, "output_text", None):
                print(response.output_text)
                process_query = False
                continue

            assistant_output = response.output
            input_list += assistant_output

            # one or several function calls -> process and call the LLM
            # Execute all tool calls in parallel if multiple are suggested
            tool_calls = []
            for item in assistant_output:
                if item.type != "function_call":
                    continue
                tool_args = json.loads(item.arguments)
                tool_name = item.name
                print(f"Calling tool {tool_name} with args {tool_args}")
                tool_calls.append(
                    (item, self.session.call_tool(tool_name, arguments=tool_args))
                )

            if tool_calls:
                # Optimize for single call: avoid gather overhead
                if len(tool_calls) == 1:
                    item, coro = tool_calls[0]
                    try:
                        result = await coro
                        output_payload = json.dumps(result.structuredContent["result"])
                    except Exception as e:
                        output_payload = json.dumps({"error": str(e)})
                    input_list.append(
                        {
                            "type": "function_call_output",
                            "call_id": item.call_id,
                            "output": output_payload,
                        }
                    )
                else:
                    # Multiple calls: run concurrently
                    start_time = time.time()

                    results = await asyncio.gather(
                        *(coro for _, coro in tool_calls), return_exceptions=True
                    )

                    total_elapsed = time.time() - start_time
                    print(
                        f"All tools completed in {total_elapsed:.2f}s total"
                    )                    

                    for (item, _), result in zip(tool_calls, results):
                        if isinstance(result, Exception):
                            output_payload = json.dumps({"error": str(result)})
                        else:
                            output_payload = json.dumps(
                                result.structuredContent["result"]
                            )
                        input_list.append(
                            {
                                "type": "function_call_output",
                                "call_id": item.call_id,
                                "output": output_payload,
                            }
                        )

            # call the LLM again with one or more results from tool calls
            response = await self.openai.responses.create(
                model="gpt-5-nano",
                tools=self.available_tools,
                input=input_list,
                tool_choice="auto",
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

                self.available_tools = [
                    {
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.inputSchema,
                    }
                    for tool in response.tools
                ]

                await self.chat_loop()


async def main():
    chatbot = MCP_ChatBot()
    await chatbot.connect_to_server_and_run()


if __name__ == "__main__":
    asyncio.run(main())
