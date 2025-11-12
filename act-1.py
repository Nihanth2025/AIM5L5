from config import HF_API_KEY
import requests
from PIL import Image
import io
import os
from colorama import init, Fore, Style
import json
init(autoreset=True)



def query_hf_api(api_url, payload=None, files=None, method="post"):
    headers={"Authorization": f"Bearer {HF_API_KEY}"}
    try:
        if method.lower()== "post":
            response=requests.post(api_url, headers=headers, json=payload, files=files)
        else:
            response=requests.get(api_url, headers=headers, params=payload)
        if response.status_code !=200:
            raise Exception(f"Error: {response.status_code} - {response.text}")
        return response.content
    except Exception as e:
        print(f"{Fore.RED}Error while calling API: {e}")
        raise
def get_basic_caption(image, model="nlpconnect/vit-gpt2-image-captioning"):
    print(f"{Fore.YELLOW}Generating caption for image...")
    api_url=f"https://api-inference.huggingface.co/models/{model}"
    buffered=io.BytesIO()
    image.save(buffered, format="JPEG")
    buffered.seek(0)
    headers={"Authorization": f"Bearer {HF_API_KEY}"}
    response=requests.post(api_url, headers=headers, data=buffered.read())
    result=response.json()
    if isinstance(result, dict) and "error" in result:
        return(f"Error: {result['error']}")
    
    caption=result[0].get("generated_text", "no caption generated")
    return caption

def generate_text(prompt, model="gpt2", max_new_tokens=60):
    print(f"{Fore.YELLOW}Generating text for prompt: {prompt}")
    api_url=f"https://api-inference.huggingface.co/models/{model}"
    payload={"inputs": prompt, "max_new_tokens": max_new_tokens}
    text_bytes=query_hf_api(api_url, payload)
    try:
        result=json.loads(text_bytes.decode("utf-8"))
    except Exception as e:
        raise Exception(f"Error decoding response: {e}")
    if isinstance(result, dict) and "error" in result:
        raise Exception(f"Error decoding response: {e}")
    generated=result[0].get("generated_text","")
    return generated