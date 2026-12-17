import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).parent / "rag_server.py"


async def main():
    server = StdioServerParameters(command=sys.executable, args=[str(SERVER)])

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Tools:", [tool.name for tool in tools.tools])

            templates = await session.list_resource_templates()
            print("Resources:", [t.uriTemplate for t in templates.resourceTemplates])

            prompts = await session.list_prompts()
            print("Prompts:", [prompt.name for prompt in prompts.prompts])

            print("\n=== search_documents ===")
            result = await session.call_tool(
                "search_documents", {"query": "How many vacation days do employees get?"}
            )
            print(result.content[0].text)

            print("\n=== docs://resume.txt ===")
            resource = await session.read_resource("docs://resume.txt")
            print(resource.contents[0].text[:500])

            print("\n=== ask_documents ===")
            prompt = await session.get_prompt(
                "ask_documents", {"question": "What programming languages does the candidate know?"}
            )
            print(prompt.messages[0].content.text)


if __name__ == "__main__":
    asyncio.run(main())