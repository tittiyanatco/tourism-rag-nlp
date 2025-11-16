# dspy_optimizer_real.py
"""
🌟 DSPy Optimizer with REAL Retriever Support
==============================================

Usage:
  # Mock retriever (ไม่ต้องเปิด OpenSearch)
  python dspy_optimizer_real.py
  
  # Real retriever (ต้องเปิด OpenSearch)
  python dspy_optimizer_real.py --real
"""

import sys
sys.path.insert(0, ".")

from app.dspy_optimizer_system import DSPyTourismOptimizer
from app.retrieval.search_pipeline import SearchPipeline
from app.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    import sys
    
    # Check if --real flag
    use_real = "--real" in sys.argv or "--real-retriever" in sys.argv
    
    if use_real:
        print("\n" + "="*80)
        print("🔍 REAL RETRIEVER MODE")
        print("="*80)
        print("\n⚠️  Requirements:")
        print("   1. OpenSearch must be running (localhost:9200)")
        print("   2. Data must be indexed (thai_tourism_full)")
        print("   3. This will take LONGER (~10-15 minutes)")
        print("\n")
        
        # Initialize SearchPipeline
        try:
            print("🚀 Initializing SearchPipeline...")
            search_pipeline = SearchPipeline()
            print("✅ SearchPipeline ready\n")
            
            # Create optimizer with REAL retriever
            optimizer = DSPyTourismOptimizer(
                search_pipeline=search_pipeline,
                use_real_retriever=True  # ← KEY!
            )
            
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("\n💡 Make sure:")
            print("   - OpenSearch is running")
            print("   - Index 'thai_tourism_full' exists")
            print("   - Run: curl http://localhost:9200/_cat/indices")
            return
            
    else:
        print("\n" + "="*80)
        print("🎭 MOCK RETRIEVER MODE (Default)")
        print("="*80)
        print("\n✅ No OpenSearch needed")
        print("✅ Fast optimization (~3-5 minutes)")
        print("\n💡 To use REAL retriever:")
        print("   python dspy_optimizer_real.py --real")
        print("\n")
        
        # Create optimizer with MOCK retriever
        optimizer = DSPyTourismOptimizer(
            use_real_retriever=False  # ← Default
        )
    
    # Run optimization
    print("🎓 Starting optimization...\n")
    optimized, metrics = optimizer.run_full_optimization(method="bootstrap")
    
    print("\n" + "="*80)
    print("✅ OPTIMIZATION COMPLETE!")
    print("="*80)
    print(f"\nMode: {'REAL Retriever' if use_real else 'MOCK Retriever'}")
    print(f"Score: {metrics['average_score']:.3f}")
    print(f"Model saved in: optimized_models/")
    print("\n")


if __name__ == "__main__":
    main()