import google.generativeai as genai
import asyncio

# IMPORTANT: Replace with your actual Gemini API key
GEMINI_API_KEY = "AIzaSyDgvd1_qZw_WTJjIa-PFst2DD5hs9Jiq5M"
genai.configure(api_key=GEMINI_API_KEY)

async def list_gemini_models():
    print("Listing available Gemini models and their supported methods:")
    for m in genai.list_models():
        if "generateContent" in m.supported_generation_methods:
            print(f"Model Name: {m.name}, Display Name: {m.display_name}, Supported Methods: {m.supported_generation_methods}")

if __name__ == "__main__":
    asyncio.run(list_gemini_models())