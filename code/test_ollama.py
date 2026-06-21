from langchain_ollama import ChatOllama

print("--- Testing Your Local Models ---")

# 1. Test Your Existing Text Model (Agent 3 Auditor)
try:
    print("Testing qwen3:4b (Text)...")
    text_llm = ChatOllama(model="qwen3:4b", temperature=0)
    text_response = text_llm.invoke("Reply with exactly one word: Functional.")
    print(f"Text Model Response: '{text_response.content.strip()}'\n")
except Exception as e:
    print(f"Text Model Error: {e}\n")

# 2. Test Your New Vision Model (Agents 1 & 2)
try:
    print("Testing qwen2.5-vl:3b (Vision)...")
    vision_llm = ChatOllama(model="qwen2.5vl:3b", temperature=0)
    vision_response = vision_llm.invoke("Confirm you can process input directives.")
    print(f"Vision Model Text Response: '{vision_response.content.strip()}'\n")
except Exception as e:
    print(f"Vision Model Error: {e}\n")

print("--- Diagnostics Complete ---")