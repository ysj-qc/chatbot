import os
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

llm = ChatOpenAI(
    base_url="https://api.deepseek.com/v1",
    model="deepseek-flash",
    api_key=os.environ["API_KEY"],
)

class State(TypedDict):
    topic: str
    draft: str
    feedback: str
    approved: bool

# 节点1：根据主题和上一轮反馈生成邮件草稿
def write_email(state: State) -> dict:
    if state.get("feedback"):
        prompt = ("根据上一轮草稿的修改意见进行修改"
                  f"草稿为{state['draft']}"
                  f"修改意见是{state['feedback']}"
                  )    
    else:
        # 首次生成
        prompt = f"根据主题{state['topic']}写一封专业的职场邮件，要求简短清晰"

    response = llm.invoke(prompt)

    return {"draft": response.content}

# 节点2：暂停等待人工审批
def human_review(state: State) -> dict:
    decision = interrupt({"draft": state["draft"]})
    if decision == "approve":
        return {"approved": True}
    return {"feedback": decision, "approved": False}

# 条件边
def after_human_review(state: State) -> str:
    return END if state["approved"] else "write_email"

# 构建图
builder = StateGraph(State)

builder.add_node("write_email", write_email)
builder.add_node("human_review", human_review)

builder.add_edge(START, "write_email")
builder.add_edge("write_email", "human_review")

builder.add_conditional_edges("human_review", after_human_review)

# InMemorySaver 保存执行进度，让 interrupt 暂停后能恢复
# interrupt 函数必须和checkpointer搭配使用
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "email-1"}}

# 第一次调用
result = graph.invoke({"topic": "祝团队周末愉快"}, config=config)
print("=== 第I版草稿 ===")

print(type(result))             # 看 result 的实际类型
print(result.keys())            # 确认是字典后，看它有哪些键
print(result["__interrupt__"])  # 看这个键对应的数据长什么样

print(result["__interrupt__"][0].value["draft"])

# 第二次调用
result = graph.invoke(Command(resume="太正式了，不够轻松"), config=config)
print("\n=== 第II版草稿 ===")
print(result["__interrupt__"][0].value["draft"])

# 第三次调用
result = graph.invoke(Command(resume="approve"), config=config)
print("\n=== 最终发送版 ===")
print(result["draft"])