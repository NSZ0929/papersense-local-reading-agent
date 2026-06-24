import os

from dotenv import load_dotenv
from ollama import Client


# 读取项目根目录中的 .env 配置文件
load_dotenv()

# 获取本地 Ollama 服务地址；第二个值是未配置时的默认备用地址
host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

# 获取要调用的模型名称
model = os.getenv("OLLAMA_MODEL")

# 如果 .env 中遗漏了模型名，立刻报错，而不是悄悄使用错误配置
if not model:
    raise RuntimeError("Missing OLLAMA_MODEL in .env")

# 创建连接本机 Ollama 的客户端
client = Client(host=host)

# 发送一个极短请求，验证整条本地 AI 调用链路
response = client.chat(
    model=model,
    messages=[
        {
            "role": "user",
            "content": 'Reply with only this JSON: {"status":"ok"}',
        }
    ],
    format="json",
    think=False,
    options={
        "temperature": 0,
        "num_ctx": 4096,
    },
)

# 输出模型最终回复
print(response.message.content)