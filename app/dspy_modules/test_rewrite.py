# test_rewrite.py
import dspy
from config import DSPyConfig
from modules import QueryRewriter

# 1) ตั้งค่า DSPy ให้เหมือนระบบจริง
config = DSPyConfig(
    model_name="gpt-4o",
    api_key=None,      # ถ้าใน env มี OPENAI_API_KEY แล้วไม่ต้องใส่
    max_tokens=300,
    temperature=0.3
)
config.setup()

# 2) โหลดโมดูล rewrite ที่ผ่านการ optimize แล้ว (DSPy จะใช้ prompt ที่ optimize แล้วทันที)
rewriter = QueryRewriter()

# 3) Query ที่จะเทสให้เห็นชัดเจน
queries = [
    "อยากเที่ยวเชียงใหม่แบบธรรมชาติ",
    "หาที่เที่ยวลับๆ ในภูเก็ต",
    "แนะนำวัดในกรุงเทพ"
]

print("\n================ QUERY REWRITE DEMO ================\n")

for q in queries:
    new_query = rewriter(query=q, context="thai tourism")
    
    print("Original :", q)
    print("Rewritten:", new_query)
    print("--------------------------------------------------")

print("\n====================================================\n")
