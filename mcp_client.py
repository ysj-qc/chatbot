import os
import asyncio
import json

from contextlib import asynccontextmanager
from openai import OpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

API_KEY = os.environ.get("API_KEY")
BASE_URL = os.environ.get("BASE_URL")

if not API_KEY or not BASE_URL:
    raise RuntimeError("Please Set Your API_KEY And/Or BASE_URL First")

MCP_server = "./mcp_server.py"

llm = OpenAI(api_key=API_KEY, base_url=BASE_URL)

@asynccontextmanager
async def mcp_connect(server_script):
    """链接本地 MCP Server的固定写法，照写"""

    params = StdioServerParameters(
        command="python", args=[server_script]
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session

async def main():
    async with mcp_connect(MCP_server) as session:
        # 从 MCP Server 动态获取工具列表
        # 转换成 OpenAI SDK 要求的格式
        mcp_tools = await session.list_tools()
        tools = []
        for tool in mcp_tools.tools:
            tools.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                }
            })

        #打印从 Server 获取到的工具信息
        print(f"MCP Server已连接，获取到 {len(tools)} 个工具")
        for t in tools:
            print(f"    -  {t['function']['name']}: {t['function']['description'].split(chr(10))[0]}")
        print()

        # Agent 循环（和前面的编程 Agent 结构一模一样）
        messages = [{"role": "system", "content": "你是一个 Github 助手"}]
        print("输入问题开始对话，输入 q 退出：")

        while True:
            user_input = input("你：")
            if user_input.strip() == "q":
                break

            messages.append({"role": "user", "content": user_input})

            while True:
                response = llm.chat.completions.create(
                    model="deepseek-flash",
                    messages=messages,
                    tools=tools,
                    extra_body={"reasoning_effort": "high"}
                )

                msg = response.choices[0].message

                messages.append(msg)
                if msg.content:
                    print(f"AI: {msg.content}\n")

                # 模型不再请求工具，说明本轮任务结束，退出内层循环
                if not msg.tool_calls:
                    break

                for tool_call in msg.tool_calls:
                    args = json.loads(tool_call.function.arguments)

                    # 通过 MCP 协议调用远程工具
                    result = await session.call_tool(
                        tool_call.function.name,
                        arguments=args,
                    )

                    tool_result = result.content[0].text

                    print(f"    [MCP] {tool_call.function.name}{args}")
                    print(f"    [RESULT] {tool_result[:200]}")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_result,
                    })

asyncio.run(main())
