import os
import asyncio
from google import genai

# Credentials and project settings come from environment variables.
# Set GOOGLE_APPLICATION_CREDENTIALS to your service-account JSON path.

# Initialize the Vertex AI client.
client = genai.Client(
    vertexai=True,
    project=os.environ["GOOGLE_CLOUD_PROJECT"],
    location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
)

def run_single_inference(prompt):
    print(f"正在发送请求: {prompt}")
    try:
        # 核心区别：使用的是 client.models 而不是 client.aio.models
        resp = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt,
        )
        print("✅ 采样成功！")
        return resp.text
    except Exception as e:
        print(f"❌ 采样失败: {e}")
        return None

if __name__ == "__main__":
    # 我们先仅仅测试一次简单的调用，确保链路 100% 通畅
    test_prompt = "基于当前视觉和物理状态，预测下一步动作。"
    
    result = run_single_inference(test_prompt)
    
    if result:
        print(f"模型回复:\n{result}")