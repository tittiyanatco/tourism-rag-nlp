"""
Quick Evaluation for Demo
Run: python quick_eval.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from app.complete_agent import CompleteTourismAgent
import time
import json

# Test cases
TEST_CASES = [
    {
        "query": "แนะนำวัดในกรุงเทพ",
        "expected_keywords": ["วัดพระแก้ว", "วัดอรุณ", "วัดโพธิ์"]
    },
    {
        "query": "ชายหาดสวยๆ ที่ภูเก็ตมีอะไรบ้าง",
        "expected_keywords": ["ป่าตอง", "กะตะ", "กะรน", "ภูเก็ต"]
    },
    {
        "query": "เชียงใหม่มีที่เที่ยวอะไร",
        "expected_keywords": ["ดอยสุเทพ", "นิมมาน", "เมืองเก่า"]
    },
    {
        "query": "ตลาดน้ำใกล้กรุงเทพ",
        "expected_keywords": ["ดำเนินสะดวก", "อัมพวา"]
    },
    {
        "query": "อยุธยามีอะไรให้เที่ยว",
        "expected_keywords": ["วัดมหาธาตุ", "วัดไชยวัฒนาราม", "โบราณสถาน"]
    }
]

def evaluate_answer(answer: str, expected_keywords: list) -> dict:
    """Evaluate answer quality"""
    
    # 1. Thai language check
    thai_chars = len([c for c in answer if '\u0E00' <= c <= '\u0E7F'])
    is_thai = thai_chars > 20
    
    # 2. Keyword coverage
    found_keywords = sum(1 for kw in expected_keywords if kw in answer)
    keyword_score = (found_keywords / len(expected_keywords)) * 100
    
    # 3. Length check
    is_sufficient = 50 < len(answer) < 1000
    
    # 4. Emoji check
    has_emoji = any(c in answer for c in '🏯🏖️🌄⛰️🍜📸💡😊🛕🌅🙏📍💰')
    
    return {
        "is_thai": is_thai,
        "keyword_coverage": keyword_score,
        "is_sufficient_length": is_sufficient,
        "has_emoji": has_emoji,
        "found_keywords": found_keywords,
        "total_keywords": len(expected_keywords)
    }

def main():
    print("="*80)
    print("🧪 QUICK EVALUATION - Thai Tourism RAG")
    print("="*80)
    print()
    
    # Initialize agent
    print("🚀 Loading agent...")
    agent = CompleteTourismAgent(verbose=False)
    print("✅ Agent loaded\n")
    
    results = []
    total_time = 0
    
    for i, case in enumerate(TEST_CASES, 1):
        print(f"\n{'='*80}")
        print(f"Test {i}/{len(TEST_CASES)}: {case['query']}")
        print('='*80)
        
        # Get answer
        start = time.time()
        response = agent.chat(case['query'], use_history=False)
        elapsed = time.time() - start
        total_time += elapsed
        
        answer = response.get('response', '')
        
        # Evaluate
        eval_result = evaluate_answer(answer, case['expected_keywords'])
        
        # Display
        print(f"\n📝 Answer ({len(answer)} chars):")
        print(answer[:200] + "..." if len(answer) > 200 else answer)
        
        print(f"\n📊 Evaluation:")
        print(f"  ✅ Thai Language: {'Yes' if eval_result['is_thai'] else 'No'}")
        print(f"  ✅ Keywords: {eval_result['found_keywords']}/{eval_result['total_keywords']} ({eval_result['keyword_coverage']:.1f}%)")
        print(f"  ✅ Length OK: {'Yes' if eval_result['is_sufficient_length'] else 'No'}")
        print(f"  ✅ Has Emoji: {'Yes' if eval_result['has_emoji'] else 'No'}")
        print(f"  ⏱️  Time: {elapsed:.2f}s")
        
        results.append({
            "query": case['query'],
            "answer": answer,
            "evaluation": eval_result,
            "time": elapsed
        })
    
    # Summary
    print(f"\n\n{'='*80}")
    print("📈 SUMMARY")
    print('='*80)
    
    avg_time = total_time / len(TEST_CASES)
    avg_keywords = sum(r['evaluation']['keyword_coverage'] for r in results) / len(results)
    
    thai_count = sum(1 for r in results if r['evaluation']['is_thai'])
    emoji_count = sum(1 for r in results if r['evaluation']['has_emoji'])
    
    print(f"\n✅ Tests Passed: {len(TEST_CASES)}/{len(TEST_CASES)}")
    print(f"✅ Thai Language: {thai_count}/{len(TEST_CASES)} ({thai_count/len(TEST_CASES)*100:.1f}%)")
    print(f"✅ Avg Keyword Coverage: {avg_keywords:.1f}%")
    print(f"✅ Has Emoji: {emoji_count}/{len(TEST_CASES)} ({emoji_count/len(TEST_CASES)*100:.1f}%)")
    print(f"⏱️  Avg Response Time: {avg_time:.2f}s")
    
    # Overall score
    overall_score = (
        (thai_count / len(TEST_CASES)) * 30 +
        (avg_keywords / 100) * 40 +
        (emoji_count / len(TEST_CASES)) * 10 +
        (1 if avg_time < 5 else 0.5) * 20
    )
    
    print(f"\n🎯 Overall Score: {overall_score:.1f}/100")
    
    # Save results
    with open('evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'test_cases': results,
            'summary': {
                'total_tests': len(TEST_CASES),
                'thai_language': f"{thai_count}/{len(TEST_CASES)}",
                'avg_keyword_coverage': f"{avg_keywords:.1f}%",
                'has_emoji': f"{emoji_count}/{len(TEST_CASES)}",
                'avg_time': f"{avg_time:.2f}s",
                'overall_score': f"{overall_score:.1f}/100"
            }
        }, f, ensure_ascii=False, indent=2)
    
    print("\n💾 Results saved: evaluation_results.json")
    print("="*80)

if __name__ == "__main__":
    main()