import os
import base64
import io
import requests

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TOKEN = os.getenv("AIPIPE_TOKEN")

if not TOKEN:
    raise Exception("AIPIPE_TOKEN not found")

class ImageRequest(BaseModel):
    image_base64: str
    question: str


@app.post("/answer-image")
def answer_image(request: ImageRequest):

    # Remove data:image/png;base64, if present
    image_data = request.image_base64

    if "," in image_data:
        image_data = image_data.split(",")[1]

    url = "https://aipipe.org/openrouter/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json"
}

body = {
    "model": "openai/gpt-4.1-nano",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"""Answer only.

Question:
{request.question}

If the answer is numeric, return only the number.
No units.
No explanation.
"""
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_data}"
                    }
                }
            ]
        }
    ]
}

r = requests.post(url, headers=headers, json=body)

print(r.status_code)
print(r.text)

r.raise_for_status()

answer = r.json()["choices"][0]["message"]["content"].strip()

return {"answer": answer}
