import os
from openai import OpenAI

API_KEY = os.environ.get("API_KEY")
BASE_URL = os.environ.get("BASE_URL")

if not API_KEY or not BASE_URL:
    raise RuntimeError("Please set your API_KEY or/and BASE_URL up first!")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

messages = [{"role": "system", "content": "你是一个有用的助手"}]

print("开始聊天，输入quit以退出\n")

while True:
    user_input = input("YOU: ")
    if user_input.strip() == 'quit':
        break

    messages.append({"role": "user", "content": user_input})

    stream = client.chat.completions.create(
        model="deepseek-flash",
        messages=messages,
        stream=True,
        extra_body={"thinking": {"type": "disabled"}}
    )

    # 遍历stream中的每一个chunk
    print("AI: ", end="")
    full_reply = ""

    for chunk in stream:
        content = chunk.choices[0].delta.content

        #拼接content数据
        if content:
            print(content, end="", flush=True)
            full_reply += content
        
    # 模型说完了，换行
    print("\n")

    #完整对话进 messages
    messages.append({"role": "assistant", "content": full_reply})