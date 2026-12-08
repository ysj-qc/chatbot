import os
import sys
import asyncio

from agents import Agent, Runner, set_tracing_disabled
from agents.extensions.models.litellm_model import LitellmModel

API_KEY=os.environ["API_KEY"]
# 关闭默认的OpenAI tracing 上报
set_tracing_disabled(True)

model = LitellmModel(model="deepseek/deepseek-flash", api_key=API_KEY)

# ---不同的专员们---

# 计费专员
billing_agent = Agent(
    name="Billing",
    handoff_description="处理计费问题，包括退款、付款、订阅等问题",
    instructions="你是一个专职负责处理钱款问题的专员，认真负责，每一分钱你都会算得明明白白",
    model=model,
)

# 技术支持
technical_support_agent = Agent(
    name="tech_support",
    handoff_description="处理线上疑问，帮助用户正确使用产品，提交线上Bug",
    instructions="你是一个专职负责处理产品问题的专员，只回答APP使用问题或者Bug排查问题认真负责，每一个问题钱你都不会放过",
    model=model,
)

# 产品经理
product_manager_agent = Agent(
    name="PM",
    handoff_description="分析产品形态和行业趋势，负责产品的全生命周期管理",
    instructions="你是一个专业的产品经理，熟悉产品形态行业趋势，只对产品规划和设计做出判断",
    model=model,
)

# 任务分发者
router_agent = Agent(
    name="router",
    instructions=("你是负责分发问题到具体agent的专员，遇到问题不解答，只负责转发给正确的下游agent，所有别的agent都是你的下游"
                  "费用问题给billing，技术问题给tech_support，产品问题反馈给PM"
    ),
    handoffs=[billing_agent, technical_support_agent, product_manager_agent],
    model=model,
)

async def main():
    question = sys.argv[1]
    print(f"用户:{question}")
    result = await Runner.run(router_agent, question)

    print(f"承接者:{result.last_agent.name}")
    print(f"回复:{result.final_output}")

asyncio.run(main())