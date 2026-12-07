import os
import subprocess

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider

API_KEY = os.environ.get("API_KEY")
if not API_KEY:
    raise RuntimeError("Please set your API KEY First!")

model = OpenAIChatModel('deepseek-falsh', provider=DeepSeekProvider(api_key=API_KEY))

agent = Agent(
    model, 
    instructions="你是一个非常有技术的编程助手，可以读写文件和调试Bug来帮用户完成编程任务。\n"
                "工作流程：先理解需求，写代码，然后运行验证。如果有错误就修复并重新运行，直到确认正确。",
)

# --- 工具定义 --- 
@agent.tool_plain
def read_files(path: str) -> str:
    """
    此工具负责读取文件内容

    Args:
        path: 文件路径
    """

    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"ERROR：文件{path}未找到！请检查路径"
    

@agent.tool_plain
def write_files(path: str, content: str) -> str:
    """
    此工具负责在文件内写入

    Args:
        path: 文件路径
        content: 文件内容
    """

    with open(path, "r", encoding="utf-8") as f:
        f.write(content)

    return f"已写入{path}"

@agent.tool_plain
def run_command(command: str) -> str:
    """
    执行一条shell命令并返回输出结果。

    Args:
        command: 输入的shell命令
    """

    try:
        result = subprocess.run(
            command,
            shell=True,
            text=True,
            errors=True,
            errors="replace",
            timeout=10,
        )
        output = result.stdout

        if result.returncode != 0:
            output += f"\nERROR: {result.stderr}"
        return output or "(无输出)"
    except subprocess.TimeoutExpired:
        return "ERROR: 命令执行已超时(10s)"
    
history = []
print("Coding Agent Activated!")

while True:
    user_input = input("YOU: ")
    if user_input.strip() == 'q':
        break

    response = agent.run_sync(user_input, message_history=history)

    history = response.all_messages()

    print(f"AI: {response.output}\n")

    