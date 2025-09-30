from openai import OpenAI
from django.conf import settings

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=f"{settings.API_KEY}",
)

def get_summary(prompt):
    messages = [
        {"role": "system", "content": "You are a concise stock analyst. Give a summary of data in simple language. Keep your answer under 300 words."},
        {"role": "user", "content": prompt}
    ]

    completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V3.1-Terminus",
    messages=messages,
    )

    # Get the natural-language response
    response_text = completion.choices[0].message.content
    return response_text