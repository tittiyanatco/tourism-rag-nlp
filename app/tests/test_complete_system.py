"""
Comprehensive Test Suite
Tests all components before UI deployment
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.complete_agent import CompleteTourismAgent
from app.utils.logger import get_logger
import json

logger = get_logger(__name__)

# ============================================
# Test Functions
# ============================================

def print_section(title: str):
    """Print section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")

def test_1_initialization():
    """Test 1: Agent initialization"""
    print_section("TEST 1: Agent Initialization")
    
    try:
        agent = CompleteTourismAgent(verbose=False)
        print("✅ Agent initialized successfully")
        print(f"   Model: {agent.llm_client.model}")
        print(f"   OpenSearch: {agent.search_pipeline.searcher.index_name}")
        return agent, True
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        return None, False

def test_2_direct_search(agent: CompleteTourismAgent):
    """Test 2: Direct search"""
    print_section("TEST 2: Direct Search")
    
    try:
        result = agent.search_directly(
            query="วัดพระแก้ว กรุงเทพ",
            top_k=3
        )
        
        print(f"✅ Search successful")
        print(f"   Query: {result['query']['original']}")
        print(f"   Results: {result['total']}")
        
        if result['results']:
            print(f"\n   Top result:")
            top = result['results'][0]
            print(f"   - Province: {top.get('province', 'N/A')}")
            print(f"   - Score: {top.get('hybrid_score', 0):.3f}")
            print(f"   - Content: {top['content'][:100]}...")
        
        return True
    except Exception as e:
        print(f"❌ Search failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_3_simple_rag(agent: CompleteTourismAgent):
    """Test 3: Simple RAG"""
    print_section("TEST 3: Simple RAG (Search + Generate)")
    
    try:
        result = agent.simple_rag(
            question="แนะนำวัดสวยๆ ในกรุงเทพ 2 แห่ง",
            top_k=5
        )
        
        print(f"✅ RAG successful")
        print(f"   Question: {result['question']}")
        print(f"   Sources: {result['total_sources']}")
        print(f"\n📝 Answer:")
        print(f"   {result['answer'][:300]}...")
        
        return True
    except Exception as e:
        print(f"❌ RAG failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_4_agent_chat(agent: CompleteTourismAgent):
    """Test 4: Agent chat with reasoning"""
    print_section("TEST 4: Agent Chat (with ReAct reasoning)")
    
    try:
        result = agent.chat(
            message="หาวัดที่มีชื่อเสียงในกรุงเทพให้หน่อย",
            use_history=False
        )
        
        print(f"✅ Chat successful")
        print(f"   Success: {result['success']}")
        print(f"\n🤖 Response:")
        print(f"   {result['response'][:300]}...")
        
        if result.get('trace'):
            print(f"\n   Reasoning steps: {len(result['trace'])}")
        
        return True
    except Exception as e:
        print(f"❌ Chat failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_5_conversation_history(agent: CompleteTourismAgent):
    """Test 5: Conversation history"""
    print_section("TEST 5: Conversation History")
    
    try:
        # First message
        agent.chat("อยากไปเที่ยวภูเก็ต", use_history=True)
        
        # Follow-up message
        result = agent.chat("แล้วที่พักล่ะ", use_history=True)
        
        history = agent.get_conversation_history()
        
        print(f"✅ Conversation successful")
        print(f"   Total turns: {len(history)}")
        
        if history:
            print(f"\n   Last turn:")
            last = history[-1]
            print(f"   - User: {last['user']}")
            print(f"   - Agent: {last['agent'][:100]}...")
        
        # Reset
        agent.reset_conversation()
        print(f"\n   ✅ History reset successful")
        
        return True
    except Exception as e:
        print(f"❌ Conversation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_6_filters(agent: CompleteTourismAgent):
    """Test 6: Search with filters"""
    print_section("TEST 6: Search with Filters")
    
    try:
        result = agent.simple_rag(
            question="ชายหาดสวยๆ",
            top_k=3,
            filters={"province": "ภูเก็ต"}
        )
        
        print(f"✅ Filtered search successful")
        print(f"   Filter: province=ภูเก็ต")
        print(f"   Results: {result['total_sources']}")
        
        if result['sources']:
            print(f"\n   Results preview:")
            for i, src in enumerate(result['sources'][:3], 1):
                print(f"   {i}. {src.get('province', 'N/A')}: {src['content'][:60]}...")
        
        return True
    except Exception as e:
        print(f"❌ Filter test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_7_stats(agent: CompleteTourismAgent):
    """Test 7: Get statistics"""
    print_section("TEST 7: Agent Statistics")
    
    try:
        stats = agent.get_stats()
        
        print(f"✅ Stats retrieved successfully")
        print(f"\n   System Info:")
        print(f"   - Model: {stats['model']}")
        print(f"   - OpenSearch: {stats['opensearch_host']}:{stats['opensearch_index']}")
        print(f"   - Embedding: {stats['embedding_model']}")
        print(f"   - Reranker: {'Enabled' if stats['reranker_enabled'] else 'Disabled'}")
        
        return True
    except Exception as e:
        print(f"❌ Stats failed: {e}")
        return False

# ============================================
# Main Test Runner
# ============================================

def run_all_tests():
    """Run all tests"""
    print("\n" + "="*70)
    print("  🧪 THAI TOURISM AGENT - COMPREHENSIVE TEST SUITE")
    print("="*70)
    
    results = {}
    
    # Test 1: Initialization (required for all other tests)
    agent, success = test_1_initialization()
    results['Initialization'] = success
    
    if not success:
        print("\n" + "="*70)
        print("❌ CRITICAL: Agent initialization failed")
        print("   Cannot proceed with other tests")
        print("="*70)
        return
    
    # Run remaining tests
    tests = [
        ("Direct Search", lambda: test_2_direct_search(agent)),
        ("Simple RAG", lambda: test_3_simple_rag(agent)),
        ("Agent Chat", lambda: test_4_agent_chat(agent)),
        ("Conversation History", lambda: test_5_conversation_history(agent)),
        ("Filtered Search", lambda: test_6_filters(agent)),
        ("Statistics", lambda: test_7_stats(agent))
    ]
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n❌ Unexpected error in {test_name}: {e}")
            results[test_name] = False
    
    # Summary
    print_section("TEST SUMMARY")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, passed_test in results.items():
        status = "✅ PASS" if passed_test else "❌ FAIL"
        print(f"   {status} - {test_name}")
    
    print(f"\n   Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n" + "="*70)
        print("   🎉 ALL TESTS PASSED!")
        print("   ✅ System is ready for UI deployment")
        print("="*70)
        print("\n📝 Next steps:")
        print("   1. Run Streamlit UI: streamlit run streamlit_app.py")
        print("   2. Run FastAPI: python fastapi_app.py")
        print("   3. Access UI: http://localhost:8501")
        print("   4. Access API: http://localhost:8000/docs")
    else:
        print("\n" + "="*70)
        print("   ⚠️  SOME TESTS FAILED")
        print("   Please fix issues before deployment")
        print("="*70)

# ============================================
# Quick Tests
# ============================================

def quick_test_search():
    """Quick search test"""
    print("🔍 Quick Search Test")
    agent = CompleteTourismAgent(verbose=False)
    result = agent.search_directly("วัดพระแก้ว", top_k=3)
    print(f"✅ Found {result['total']} results")
    return result

def quick_test_rag():
    """Quick RAG test"""
    print("📚 Quick RAG Test")
    agent = CompleteTourismAgent(verbose=False)
    result = agent.simple_rag("แนะนำวัดในกรุงเทพ", top_k=3)
    print(f"✅ Answer: {result['answer'][:150]}...")
    return result

# ============================================
# CLI
# ============================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Thai Tourism Agent")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["all", "quick-search", "quick-rag"],
        default="all",
        help="Test mode"
    )
    
    args = parser.parse_args()
    
    try:
        if args.mode == "all":
            run_all_tests()
        elif args.mode == "quick-search":
            quick_test_search()
        elif args.mode == "quick-rag":
            quick_test_rag()
    except KeyboardInterrupt:
        print("\n\n⚠️  Tests interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
