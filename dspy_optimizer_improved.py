# dspy_optimizer_improved.py
"""
🚀 Improved DSPy Optimizer for Thai Tourism RAG
================================================
ปรับปรุงให้เหมาะกับโปรเจคของคุณ:
- ✅ เร็วขึ้น (ลด examples)
- ✅ Focus ภาษาไทย
- ✅ ไม่บังคับใช้ reranker
- ✅ รองรับทั้ง mock และ real retriever

Usage:
  python dspy_optimizer_improved.py              # Mock (เร็ว 3-5 นาที)
  python dspy_optimizer_improved.py --real       # Real (10-15 นาที แม่นกว่า)
  python dspy_optimizer_improved.py --no-rerank  # ปิด reranker
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import dspy
from dspy.teleprompt import BootstrapFewShot
from typing import List, Dict, Any
import json
from datetime import datetime

from app.utils.logger import get_logger
from app.utils.config import settings
from app.dspy_modules.modules import RAGModule

logger = get_logger(__name__)


# ============================================================================
# 📚 TRAINING EXAMPLES (ลดเหลือ 8 ตัวอย่าง - พอสำหรับ bootstrap)
# ============================================================================

THAI_TOURISM_EXAMPLES = [
    {
        "question": "วัดในกรุงเทพมีอะไรบ้าง",
        "answer": """ตามที่คุณถาม "วัดในกรุงเทพมีอะไรบ้าง"

คำตอบ:
ผมขอแนะนำสถานที่ท่องเที่ยวที่น่าสนใจดังนี้:

1. 🌸 วัดพระแก้ว - วัดที่สวยที่สุดในกรุงเทพ
- ตั้งอยู่ในพระบรมมหาราชวัง
- เปิด 8:30-15:30 น. ค่าเข้าชม 500 บาท

2. 🏛️ วัดอรุณ - วัดแห่งรุ่งอรุณริมแม่น้ำ
- มีเจดีย์สูงสวยงาม
- เปิด 8:00-18:00 น. ค่าเข้าชม 100 บาท

3. 🙏 วัดโพธิ์ - วัดเก่าแก่มีพระนอนใหญ่
- พระนอนขนาด 46 เมตร
- เปิด 8:30-18:30 น. ค่าเข้าชม 200 บาท

💡 เหมาะสำหรับ: ผู้ที่ชื่นชอบศิลปะและวัฒนธรรมไทย 😊"""
    },
    
    {
        "question": "ภูเก็ตมีชายหาดสวยๆ ไหม",
        "answer": """ตามที่คุณถาม "ภูเก็ตมีชายหาดสวยๆ ไหม"

คำตอบ:
ผมขอแนะนำสถานที่ท่องเที่ยวที่น่าสนใจดังนี้:

1. 🏖️ หาดป่าตอง - ชายหาดที่คึกคักที่สุด
- มีร้านอาหารและบาร์มากมาย
- เหมาะกับคนชอบความสนุกสนาน

2. 🌊 หาดกะตะ - ชายหาดสำหรับครอบครัว
- น้ำทะเลสะอาดใส
- บรรยากาศเงียบสงบ

3. 🏝️ หาดกะรน - ชายหาดเงียบสงบ
- เหมาะกับการพักผ่อน
- นักท่องเที่ยวไม่มากเกินไป

💡 เหมาะสำหรับ: ช่วงพ.ย.-เม.ย. ทะเลสวยที่สุด 😊"""
    },
    
    {
        "question": "เชียงใหม่มีที่เที่ยวอะไรบ้าง",
        "answer": """ตามที่คุณถาม "เชียงใหม่มีที่เที่ยวอะไรบ้าง"

คำตอบ:
ผมขอแนะนำสถานที่ท่องเที่ยวที่น่าสนใจดังนี้:

1. 🏛️ วัดพระธาตุดอยสุเทพ - วัดบนดอยที่มีวิวสวย
- ต้องขึ้นบันได 309 ขั้น
- ชมวิวเมืองเชียงใหม่ได้สวยมาก

2. 🛍️ ถนนนิมมาน - ถนนช้อปปิ้งสุดฮิป
- มีคาเฟ่และร้านอาหารมากมาย
- บรรยากาศชิลล์ๆ สไตล์เชียงใหม่

3. ⛰️ ดอยอินทนนท์ - ยอดเขาสูงสุดในไทย
- อากาศเย็นสบาย
- มีน้ำตกและธรรมชาติสวยงาม

💡 เหมาะสำหรับ: เช่ารถเที่ยวจะสะดวกที่สุด 🚗"""
    },
    
    {
        "question": "ตลาดน้ำใกล้กรุงเทพมีไหม",
        "answer": """ตามที่คุณถาม "ตลาดน้ำใกล้กรุงเทพมีไหม"

คำตอบ:
ผมขอแนะนำสถานที่ท่องเที่ยวที่น่าสนใจดังนี้:

1. 🛶 ตลาดน้ำดำเนินสะดวก - ตลาดน้ำใหญ่ที่สุด
- ของขายเยอะ อาหารอร่อย
- ห่างจากกรุงเทพ 80 กม. เปิดเช้า

2. 🌅 ตลาดน้ำอัมพวา - ตลาดน้ำบรรยากาศดี
- เปิดเย็นศุกร์-อาทิตย์
- ห่างจากกรุงเทพ 90 กม.

3. 🚤 ตลาดน้ำตลิ่งชัน - ตลาดน้ำในกรุงเทพ
- ใกล้ที่สุด อยู่ในเมือง
- เปิดเสาร์-อาทิตย์เช้า

💡 เหมาะสำหรับ: ไปเช้าจะได้ช้อปเต็มที่ 😊"""
    },
    
    {
        "question": "อยุธยามีอะไรให้เที่ยว",
        "answer": """ตามที่คุณถาม "อยุธยามีอะไรให้เที่ยว"

คำตอบ:
ผมขอแนะนำสถานที่ท่องเที่ยวที่น่าสนใจดังนี้:

1. 🏛️ วัดมหาธาตุ - วัดโบราณที่มีชื่อเสียง
- มีต้นโพธิ์รากถักพระเศียร
- เป็นสัญลักษณ์ของอยุธยา

2. 🛕 วัดไชยวัฒนาราม - วัดสถาปัตยกรรมเขมร
- สวยงามมาก ถ่ายรูปสวย
- เปิด 8:00-18:00 น.

3. ⛩️ วัดพนัญเชิง - วัดที่มีพระนอนยักษ์
- ยาว 42 เมตร สวยงาม
- น่าไปเที่ยวมาก

💡 เหมาะสำหรับ: ขี่จักรยานเที่ยว 1 วันพอดี 🚲"""
    },
    
    {
        "question": "กระบี่กับภูเก็ตต่างกันยังไง",
        "answer": """ตามที่คุณถาม "กระบี่กับภูเก็ตต่างกันยังไง"

คำตอบ:
ผมขอแนะนำสถานที่ท่องเที่ยวที่น่าสนใจดังนี้:

1. 🏖️ ภูเก็ต - เกาะท่องเที่ยวที่พัฒนามาก
- มีบันเทิงและร้านอาหารเยอะ
- ชีวิตราตรีคึกคัก แต่คนเยอะ ราคาสูง

2. 🏝️ กระบี่ - ธรรมชาติสวยเงียบสงบ
- ราคาถูกกว่าภูเก็ต
- เหมาะกับคนชอบผ่อนคลาย แต่ร้านน้อยกว่า

3. 🤔 เลือกยังไง - ขึ้นกับความชอบ
- ชอบสะดวก คึกคัก → ภูเก็ต
- ชอบเงียบ ธรรมชาติ → กระบี่

💡 เหมาะสำหรับ: ทั้งสองที่ดีทั้งคู่ ขึ้นกับสไตล์คุณ 😊"""
    },
    
    {
        "question": "ไปเที่ยวภาคเหนือช่วงไหนดี",
        "answer": """ตามที่คุณถาม "ไปเที่ยวภาคเหนือช่วงไหนดี"

คำตอบ:
ผมขอแนะนำสถานที่ท่องเที่ยวที่น่าสนใจดังนี้:

1. ❄️ พ.ย.-ก.พ. - ช่วงที่ดีที่สุด
- อากาศเย็นสบาย มีหมอกสวย
- ดอกซากุระบาน (เดือน ม.ค.)
- นักท่องเที่ยวเยอะมาก

2. 🌸 มี.ค.-พ.ค. - ช่วงดอกไม้บาน
- นักท่องเที่ยวน้อยกว่า
- อากาศร้อนแต่ดอกไม้สวย
- เหมาะกับคนชอบความเงียบ

3. 🌧️ มิ.ย.-ต.ค. - ช่วงฝนตก
- ไม่แนะนำให้ไปในช่วงนี้
- ฝนตกบ่อย อาจเที่ยวไม่สะดวก

💡 เหมาะสำหรับ: พ.ย.-ก.พ. คือช่วงที่ดีที่สุด 😊"""
    },
    
    {
        "question": "หาที่พักใกล้วัดพระแก้ว",
        "answer": """ตามที่คุณถาม "หาที่พักใกล้วัดพระแก้ว"

คำตอบ:
ผมขอแนะนำสถานที่ท่องเที่ยวที่น่าสนใจดังนี้:

1. 🏨 เขาสาร/พระนคร - โซนที่ใกล้ที่สุด
- เดินไปวัดพระแก้วได้ 1-2 กม.
- ราคา 500-2000 บาท/คืน
- มีโฮสเทลและโรงแรมเล็กๆ

2. 🚇 สีลม/สาธร - โซนใจกลางเมือง
- นั่ง MRT มาวัดพระแก้วสะดวก
- ราคา 1000-3000 บาท/คืน
- มีทั้งโรงแรมและคอนโด

3. 🛏️ ริมแม่น้ำ - โซนวิวสวย
- บรรยากาศดี วิวแม่น้ำ
- ราคา 2000-5000 บาท/คืน
- โรงแรมหรูๆ

💡 เหมาะสำหรับ: จอง Agoda/Booking ล่วงหน้าถูกกว่า 😊"""
    }
]


# ============================================================================
# 🎯 METRIC: ประเมินคุณภาพคำตอบ
# ============================================================================

class ThaiTourismMetric:
    """Metric สำหรับประเมินคุณภาพคำตอบภาษาไทย"""
    
    def __init__(self):
        self.name = "thai_tourism_quality"
    
    def __call__(self, example, pred, trace=None):
        """
        ประเมินคำตอบ
        
        คะแนน:
        - 1.0 = ดีมาก (มีภาษาไทย + emoji + ครบถ้วน)
        - 0.5 = ปานกลาง (มีภาษาไทยแต่ไม่ครบ)
        - 0.0 = ไม่ผ่าน (ภาษาอังกฤษหรือไม่มีข้อมูล)
        """
        answer = pred.answer if hasattr(pred, 'answer') else str(pred)
        
        # เช็คภาษาไทย
        thai_chars = len([c for c in answer if '\u0E00' <= c <= '\u0E7F'])
        if thai_chars < 10:
            return 0.0  # ไม่ใช่ภาษาไทย
        
        score = 0.5  # Base score
        
        # Bonus: มี emoji
        if any(c in answer for c in '🏯🏖️🌄⛰️🍜📸💡😊🛕🌅🙏'):
            score += 0.2
        
        # Bonus: มีข้อมูลสำคัญ (เวลา/ราคา/สถานที่)
        if any(keyword in answer for keyword in ['บาท', 'เปิด', 'น.', 'กม.', '📍', '💰']):
            score += 0.2
        
        # Bonus: ความยาวเหมาะสม
        if 100 < len(answer) < 1000:
            score += 0.1
        
        return min(score, 1.0)


# ============================================================================
# 🤖 MOCK RETRIEVER (สำหรับทดสอบไม่ต้องเปิด OpenSearch)
# ============================================================================

def mock_retriever(query: str, top_k: int = 5):
    """Mock retriever สำหรับทดสอบ"""
    
    # Mock contexts ตามคำถาม
    mock_data = {
        "วัด": ["วัดพระแก้ว ตั้งอยู่ในพระบรมมหาราชวัง เปิด 8:30-15:30 น. ค่าเข้าชม 500 บาท",
                "วัดอรุณ วัดแจ้งริมแม่น้ำเจ้าพระยา เปิด 8:00-18:00 น. ค่าเข้าชม 100 บาท",
                "วัดโพธิ์ มีพระนอนขนาดใหญ่ 46 เมตร เปิด 8:30-18:30 น. ค่าเข้าชม 200 บาท"],
        
        "ชายหาด": ["หาดป่าตอง ภูเก็ต ชายหาดคึกคักที่มีร้านอาหารและบันเทิงมากมาย",
                   "หาดกะตะ ภูเก็ต น้ำสะอาดเหมาะกับครอบครัว",
                   "หาดกะรน ภูเก็ต บรรยากาศเงียบสงบเหมาะพักผ่อน"],
        
        "เชียงใหม่": ["ดอยสุเทพ เชียงใหม่ วัดบนดอยที่มีวิวสวยงาม",
                      "ถนนนิมมาน เชียงใหม่ ถนนช้อปปิ้งและคาเฟ่สุดฮิป",
                      "วัดพระสิงห์ เชียงใหม่ วัดโบราณในเมืองเก่า"],
        
        "ตลาดน้ำ": ["ตลาดน้ำดำเนินสะดวก ของเยอะ อาหารอร่อย เปิดเช้า",
                    "ตลาดน้ำอัมพวา บรรยากาศดี เปิดเย็น ศุกร์-อาทิตย์"]
    }
    
    # หา context ที่เกี่ยวข้อง
    contexts = []
    query_lower = query.lower()
    
    for keyword, data in mock_data.items():
        if keyword in query:
            contexts.extend(data[:2])
    
    if not contexts:
        contexts = ["ข้อมูลท่องเที่ยวในประเทศไทย"]
    
    return {"contexts": contexts[:top_k], "query": query}


# ============================================================================
# 🎓 OPTIMIZER CLASS
# ============================================================================

class ThaiTourismOptimizer:
    """Optimizer สำหรับ Thai Tourism RAG"""
    
    def __init__(self, search_pipeline=None, use_reranker=True):
        """
        Initialize optimizer
        
        Args:
            search_pipeline: SearchPipeline instance (None = use mock)
            use_reranker: ใช้ reranker หรือไม่
        """
        self.search_pipeline = search_pipeline
        self.use_reranker = use_reranker
        
        # Configure DSPy
        logger.info("🔧 Configuring DSPy...")
        lm = dspy.LM(
            model=f"openai/{settings.agent_model}",
            api_key=settings.openai_api_key,
            max_tokens=1000,
            temperature=0.7
        )
        dspy.configure(lm=lm)
        
        # Create retriever
        if search_pipeline:
            logger.info("✅ Using REAL retriever")
            self.retriever = self._create_real_retriever()
        else:
            logger.info("✅ Using MOCK retriever")
            self.retriever = mock_retriever
        
        # Create RAG module
        self.rag_module = RAGModule(self.retriever)
        
        # Create metric
        self.metric = ThaiTourismMetric()
    
    def _create_real_retriever(self):
        """สร้าง real retriever จาก SearchPipeline"""
        def retriever(query: str, top_k: int = 5):
            try:
                # ปิด reranker ถ้าไม่ต้องการ
                original_rerank = self.search_pipeline.use_reranker
                if not self.use_reranker:
                    self.search_pipeline.use_reranker = False
                
                result = self.search_pipeline.search(query=query, top_k=top_k, alpha=0.5)
                
                # Restore reranker setting
                self.search_pipeline.use_reranker = original_rerank
                
                # Extract contexts
                contexts = []
                for doc in result.get("results", []):
                    text = doc.get("content") or doc.get("snippet") or ""
                    if text:
                        contexts.append(text)
                
                return {"contexts": contexts, "query": query}
            except Exception as e:
                logger.error(f"Retriever error: {e}")
                return {"contexts": [], "query": query}
        
        return retriever
    
    def prepare_trainset(self):
        """เตรียม training set จาก examples"""
        trainset = []
        
        for ex in THAI_TOURISM_EXAMPLES:
            trainset.append(
                dspy.Example(
                    question=ex["question"],
                    answer=ex["answer"]
                ).with_inputs("question")
            )
        
        logger.info(f"✅ Prepared {len(trainset)} training examples")
        return trainset
    
    def optimize(self, method="bootstrap"):
        """
        Optimize RAG module
        
        Args:
            method: "bootstrap" (เร็ว) หรือ "mipro" (ช้าแต่ดีกว่า)
        """
        logger.info(f"🎓 Starting optimization with {method}...")
        
        # Prepare data
        trainset = self.prepare_trainset()
        
        # Choose optimizer
        if method == "bootstrap":
            optimizer = BootstrapFewShot(
                metric=self.metric,
                max_bootstrapped_demos=4,  # ลดเหลือ 4 (เร็วขึ้น)
                max_labeled_demos=4
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Compile
        logger.info("⚙️ Compiling...")
        optimized = optimizer.compile(
            self.rag_module,
            trainset=trainset
        )
        
        logger.info("✅ Optimization complete!")
        return optimized
    
    def evaluate(self, rag_module, testset=None):
        """ประเมินผล RAG module"""
        if testset is None:
            testset = self.prepare_trainset()[:3]  # ใช้ 3 ตัวอย่างแรกทดสอบ
        
        logger.info("📊 Evaluating...")
        
        scores = []
        for example in testset:
            try:
                pred = rag_module(question=example.question)
                score = self.metric(example, pred)
                scores.append(score)
                logger.info(f"  Q: {example.question[:50]}... | Score: {score:.2f}")
            except Exception as e:
                logger.error(f"Evaluation error: {e}")
                scores.append(0.0)
        
        avg_score = sum(scores) / len(scores) if scores else 0.0
        logger.info(f"📈 Average Score: {avg_score:.3f}")
        
        return {"average_score": avg_score, "scores": scores}
    
    def save_model(self, rag_module, metrics):
        """บันทึก model"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = Path(f"optimized_models/tourism_rag_{timestamp}")
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        rag_module.save(str(model_dir / "model.json"))
        
        # Save metadata
        metadata = {
            "timestamp": timestamp,
            "metrics": metrics,
            "config": {
                "use_reranker": self.use_reranker,
                "model": settings.agent_model
            }
        }
        
        with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"💾 Model saved to: {model_dir}")
        return model_dir


# ============================================================================
# 🚀 MAIN
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Optimize Thai Tourism RAG")
    parser.add_argument("--real", action="store_true", help="Use real retriever (needs OpenSearch)")
    parser.add_argument("--no-rerank", action="store_true", help="Disable reranker")
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("🚀 Thai Tourism RAG Optimizer")
    print("="*80)
    
    # Setup
    search_pipeline = None
    if args.real:
        print("\n🔍 Mode: REAL Retriever")
        print("⏱️  Expected time: 10-15 minutes\n")
        
        try:
            from app.retrieval.search_pipeline import SearchPipeline
            search_pipeline = SearchPipeline()
            print("✅ SearchPipeline initialized\n")
        except Exception as e:
            print(f"❌ Error: {e}")
            print("\n💡 Make sure OpenSearch is running!")
            return
    else:
        print("\n🎭 Mode: MOCK Retriever")
        print("⏱️  Expected time: 3-5 minutes\n")
    
    # Create optimizer
    optimizer = ThaiTourismOptimizer(
        search_pipeline=search_pipeline,
        use_reranker=not args.no_rerank
    )
    
    # Optimize
    print("🎓 Starting optimization...\n")
    optimized = optimizer.optimize(method="bootstrap")
    
    # Evaluate
    print("\n📊 Evaluating...\n")
    metrics = optimizer.evaluate(optimized)
    
    # Save
    print("\n💾 Saving model...\n")
    model_dir = optimizer.save_model(optimized, metrics)
    
    # Summary
    print("\n" + "="*80)
    print("✅ OPTIMIZATION COMPLETE!")
    print("="*80)
    print(f"\n📈 Score: {metrics['average_score']:.3f}")
    print(f"💾 Model: {model_dir}")
    print(f"🔧 Reranker: {'Enabled' if not args.no_rerank else 'Disabled'}")
    print(f"🔍 Retriever: {'Real' if args.real else 'Mock'}")
    print("\n💡 Next: Update complete_agent.py to use this model")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
