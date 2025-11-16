# dspy_optimizer_system.py
"""
🌟 Advanced DSPy Optimization System for Thai Tourism Chatbot
============================================================

Features:
- High-quality few-shot examples (Thai tourism domain)
- Multi-metric evaluation (accuracy, style, helpfulness)
- Bootstrapping with advanced prompting
- Auto-save best models
- Performance comparison & analytics
"""

import dspy
from dspy.teleprompt import BootstrapFewShotWithRandomSearch
try:
    from dspy.teleprompt import MIPRO
    HAS_MIPRO = True
except ImportError:
    MIPRO = None
    HAS_MIPRO = False

try:
    from dspy.teleprompt import COPRO
    HAS_COPRO = True
except ImportError:
    COPRO = None
    HAS_COPRO = False
    
from typing import List, Dict, Optional, Callable
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import sys

# Add parent directory to path so imports work
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.utils.config import settings
from app.retrieval.search_pipeline import SearchPipeline
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================================
# 🎓 HIGH-QUALITY TRAINING EXAMPLES
# ============================================================================

TOURISM_EXAMPLES = [
    # ============ Pattern 1: สถานที่ท่องเที่ยว ============
    {
        "question": "วัดในกรุงเทพมีอะไรบ้าง แนะนำหน่อย",
        "ideal_answer": """กรุงเทพมีวัดสวยงามมากมายเลยค่ะ แนะนำ 3 วัดที่ห้ามพลาด:

🛕 **วัดพระแก้ว** - วัดที่สวยที่สุดในกรุงเทพฯ ตั้งอยู่ในพระบรมมหาราชวัง มีพระแก้วมรกตประดิษฐาน
   📍 เปิด: 08:30-15:30 น. | 💰 500 บาท

🌅 **วัดอรุณราชวราราม** - วัดแจ้งริมแม่น้ำเจ้าพระยา มีเจดีย์สูงสวยงาม แนะนำขึ้นไปชมวิวยามเช้า
   📍 เปิด: 08:00-18:00 น. | 💰 100 บาท

🙏 **วัดโพธิ์** - วัดเก่าแก่ที่มีพระนอนขนาดใหญ่ 46 เมตร และเป็นแหล่งเรียนรู้การนวดแผนไทย
   📍 เปิด: 08:30-18:30 น. | 💰 200 บาท

💡 **Tips:** แต่งตัวสุภาพ (ปิดไหล่ ปิดเข่า) และควรมาเช้าเพื่อหลีกเลี่ยงแดดร้อนค่ะ

คุณสนใจวัดไหนเป็นพิเศษ หรืออยากทราบเส้นทางการเดินทางไหมคะ? 😊""",
        "metadata": {
            "intent": "search_attractions",
            "location": "กรุงเทพมหานคร",
            "category": "วัด",
            "tone": "friendly_detailed"
        }
    },
    
    {
        "question": "ภูเก็ตมีชายหาดสวยๆ ไหม อยากไปเล่นน้ำ",
        "ideal_answer": """ภูเก็ตมีชายหาดสวยมากค่ะ! แนะนำ 3 แห่ง:

🏖️ **หาดป่าตอง** - คึกคัก มีร้านเยอะ
🌊 **หาดกะตะ** - ครอบครัว น้ำสะอาด
🏝️ **หาดกะรน** - เงียบ ผ่อนคลาย

💡 **ช่วงที่ดี:** พ.ย.-เม.ย. (ทะเลสวย ไม่มีฝน)

คุณชอบชายหาดแบบไหนคะ? 😊""",
        "metadata": {
            "intent": "search_attractions",
            "location": "ภูเก็ต",
            "category": "ชายหาด",
            "tone": "enthusiastic_helpful"
        }
    },

    {
        "question": "เชียงใหม่มีที่เที่ยวอะไรบ้าง",
        "ideal_answer": """เชียงใหม่มีเยอะค่ะ แบ่งตามโซน:

🏛️ **ในเมือง:** วัดพระสิงห์, ถนนนิมมาน
⛰️ **นอกเมือง:** ดอยสุเทพ, ดอยอินทนนท์
🐘 **กิจกรรม:** Elephant Park, ล่องแก่ง

💡 **ช่วงที่ดี:** พ.ย.-ก.พ. (อากาศเย็น 15-25°C)

สนใจเที่ยวแบบไหนคะ? 😊""",
        "metadata": {
            "intent": "recommendation",
            "location": "เชียงใหม่",
            "tone": "comprehensive_organized"
        }
    },

    # ============ Pattern 2: เวลาเปิด-ปิด / ราคา ============
    {
        "question": "วัดพระแก้วเปิดกี่โมง ค่าเข้าเท่าไหร่",
        "ideal_answer": """วัดพระแก้วเปิดทุกวันค่ะ ⏰

**เวลาทำการ:** 08:30 - 15:30 น.
**ค่าเข้าชม:** ชาวต่างชาติ 500 บาท | คนไทยฟรี

**Tips:**
- แต่งตัวสุภาพ (ปิดไหล่ ปิดเข่า)
- มาแต่เช้าหลีกเลี่ยงแดด

**เส้นทาง:** MRT สนามไชย เดิน 10 นาที""",
        "metadata": {
            "intent": "information",
            "info_type": "hours_price",
            "tone": "detailed_practical"
        }
    },

    {
        "question": "สวนสัตว์เชียงใหม่เปิดกี่โมง",
        "ideal_answer": """สวนสัตว์เชียงใหม่เปิดทุกวันค่ะ 🦁

**เวลาทำการ:**
🕗 เปิด: 08:00 - 17:00 น. (ทุกวัน)
🌙 Night Safari: 18:30 - 22:00 น.

**ค่าเข้าชม:**
👨‍👩‍👧 ผู้ใหญ่: 150 บาท
👶 เด็ก: 70 บาท
🚌 รถราง (ชมสวนสัตว์): 20 บาท

**💡 Tips:**
- 🌤️ มาตอนเช้า 08:00-10:00 น. สัตว์จะมีความกระฉับกระเฉง
- 🐧 อย่าพลาด "การให้อาหารเพนกวิน" เวลา 10:30 น. และ 15:00 น.
- 🥪 มีโซนปิกนิก นำอาหารเข้าได้
- 🅿️ ที่จอดรถฟรี

**เส้นทาง:** อยู่ติดถนนห้วยแก้ว ห่างจากตัวเมืองประมาณ 15 นาที

ต้องการทราบเกี่ยวกับ Night Safari ด้วยไหมคะ? 🌙""",
        "metadata": {
            "intent": "information",
            "info_type": "hours",
            "tone": "family_friendly"
        }
    },

    # ============ Pattern 3: การเปรียบเทียบ ============
    {
        "question": "ภูเก็ตกับกระบี่ ไปไหนดีกว่ากัน",
        "ideal_answer": """แนะนำตามสไตล์ค่ะ:

**🏖️ ภูเก็ต**
✅ สะดวกสบาย ร้านเยอะ
✅ มีเด็ก (หาดปลอดภัย)
❌ นักท่องเที่ยวเยอะ ราคาสูง

**🛶 กระบี่**
✅ ธรรมชาติสวย เงียบสงบ
✅ ราคาถูกกว่า
❌ การเดินทางยุ่งยาก

💡 ครอบครัว→ภูเก็ต | คู่รัก→กระบี่ 😊""",
        "metadata": {
            "intent": "comparison",
            "locations": ["ภูเก็ต", "กระบี่"],
            "tone": "balanced_informative"
        }
    },

    # ============ Pattern 4: แนะนำตาม Budget ============
    {
        "question": "อยากไปเที่ยวทะเล 3 วัน 2 คืน งบไม่เกิน 10,000",
        "ideal_answer": """งบ 10,000 บาท แนะนำ 3 ที่:

**1️⃣ เกาะสมุย** (8,000-10,000 บาท)
✈️ บิน 5,000 | 🏨 ที่พัก 1,500/คืน

**2️⃣ หัวหิน** (6,000-8,000 บาท) 💚
🚗 รถตู้ 400 | 🏨 ที่พัก 1,000/คืน

**3️⃣ เกาะล้าน** (5,000-6,000 บาท) 🎯
🚗 รถ+เรือ 500 | 🏨 ที่พัก 800/คืน

คุณชอบที่ไหนคะ? 😊""",
        "metadata": {
            "intent": "recommendation",
            "constraint": "budget",
            "tone": "practical_budget_conscious"
        }
    },

    # ============ Pattern 5: เส้นทาง ============
    {
        "question": "จากกรุงเทพไปเชียงใหม่ไปยังไง",
        "ideal_answer": """มี 4 ทางเลือกค่ะ:

✈️ **เครื่องบิน** - 1.5 ชม. | 1,500-3,000 บาท (เร็วที่สุด)
🚆 **รถไฟ** - 12-15 ชม. | 700-1,500 บาท (ดูวิวสวย)
🚌 **รถบัส** - 9-11 ชม. | 500-900 บาท (ประหยัด)
🚗 **ขับเอง** - 8-9 ชม. | 700 กม.

💡 รีบ→เครื่องบิน | สบาย→รถไฟ 😊""",
        "metadata": {
            "intent": "directions",
            "route": "กรุงเทพ-เชียงใหม่",
            "tone": "comprehensive_options"
        }
    },

    # ============ Pattern 6: Follow-up & Conversational ============
    {
        "question": "ขอเบอร์โทรวัดพระแก้วหน่อย",
        "ideal_answer": """วัดพระแก้วติดต่อได้ที่ศูนย์บริการนักท่องเที่ยวพระบรมมหาราชวังค่ะ 📞

**ติดต่อ:**
☎️ โทร: 02-224-3290, 02-623-5500
🌐 เว็บไซต์: www.royalgrandpalace.th
📧 อีเมล: info@palaces.thai.net

**ช่วงเวลาที่ติดต่อได้:**
🕗 จันทร์-ศุกร์: 08:30-16:30 น.

**💡 ข้อมูลเพิ่มเติม:**
- ตรวจสอบการปิด-เปิด (วันพระราชพิธีพิเศษ)
- ข้อมูลการเข้าชมสำหรับกลุ่ม
- จองมัคคุเทศก์

ต้องการข้อมูลอะไรเพิ่มเติมไหมคะ? 😊""",
        "metadata": {
            "intent": "information",
            "info_type": "contact",
            "tone": "concise_helpful"
        }
    },

    {
        "question": "แถวนั้นมีร้านอาหารอร่อยๆ ไหม",
        "ideal_answer": """แถวพระบรมมหาราชวังมีร้านอาหารอร่อยๆ เยอะเลยค่ะ! 🍜

**🥘 ใกล้ๆ วัดพระแก้ว:**

1. **ครัวอัปษร** (ระยะ 300 ม.)
   - อาหารไทยต้นตำรับ รสชาติดี
   - ราคา: 80-200 บาท/จาน
   - แนะนำ: ผัดไทย, ต้มยำกุ้ง

2. **Tha Maharaj** (ระยะ 500 ม.)
   - ฟู้ดคอร์ท ร้านอาหารหลากหลาย
   - ริมแม่น้ำ บรรยากาศดี
   - ราคา: 100-300 บาท/คน

3. **ตลาดริมน้ำเจ้าพระยา** (ระยะ 800 ม.)
   - อาหารพื้นเมือง ของหวาน
   - ราคาประชาชน 50-150 บาท

**🚶 เดินเท้าไปได้:** ริมแม่น้ำฝั่งตะวันออก, ถนนมหาราช
**🚇 BTS/MRT:** ใกล้สถานีสนามไชย

ชอบทานอาหารแบบไหนคะ? ไทย นานาชาติ หรือขนมหวาน? 😊""",
        "metadata": {
            "intent": "recommendation",
            "category": "ร้านอาหาร",
            "tone": "local_tips"
        }
    },

    # ============ Pattern 7: Seasonal / Best Time ============
    {
        "question": "ตอนนี้ไปภูเก็ตดีไหม",
        "ideal_answer": """ช่วงนี้ (พฤศจิกายน) เป็นช่วงที่ดีมากเลยค่ะ! ⛱️🌞

**✅ พฤศจิกายน - เมษายน (ฤดูแล้ง - High Season)**
🌤️ อากาศ: แดดสวย ไม่มีฝน
🌊 ทะเล: น้ำใส คลื่นสงบ เหมาะดำน้ำ
🌡️ อุณหภูมิ: 25-32°C สบายๆ
⭐ **ข้อดี:** 
- ทัศนวิสัยดี ถ่ายรูปสวย
- เที่ยวได้ทุกกิจกรรม (เกาะ, ดำน้ำ, ล่องเรือ)
- ไม่ต้องกังวลเรื่องฝน
❌ **ข้อเสีย:**
- นักท่องเที่ยวเยอะ
- ราคาที่พักแพงกว่าปกติ 30-50%

---

**❌ พฤษภาคม - ตุลาคม (ฤดูฝน - Low Season)**
🌧️ อากาศ: ฝนตกบ่อย คลื่นลมแรง
🌊 ทะเล: คลื่นใหญ่ น้ำไม่ใส
⚠️ **ข้อควรระวัง:** เรือออกเกาะอาจงดเดินเรือ
💰 **ข้อดี:** ที่พักถูกกว่ามาก (ลด 40-60%)

---

**💡 คำแนะนำ:**
- 🎯 **ช่วงนี้** (พ.ย.) → GO! สภาพอากาศดีที่สุด
- 💰 **ประหยัดงบ** → รอช่วงมิ.ย.-ก.ย. (แต่เสี่ยงฝน)
- 👫 **Honeymoon** → ธ.ค.-ก.พ. (สภาพอากาศสมบูรณ์แบบ)

จองเลยค่ะ! หรืออยากทราบข้อมูลที่พักด้วยไหม? 😊""",
        "metadata": {
            "intent": "information",
            "info_type": "best_time",
            "tone": "timely_actionable"
        }
    }
]


# ============================================================================
# 🎯 ADVANCED EVALUATION METRICS
# ============================================================================

class TourismEvaluator:
    """Multi-metric evaluator for tourism chatbot"""
    
    def __init__(self):
        self.weights = {
            'content_accuracy': 0.30,
            'style_match': 0.25,
            'helpfulness': 0.20,
            'thai_language': 0.15,
            'emoji_usage': 0.10
        }
    
    def evaluate(self, example, pred, trace=None) -> float:
        """
        Comprehensive evaluation
        
        Returns: score 0.0-1.0
        """
        answer = self._extract_answer(pred)
        ideal = example.ideal_answer
        
        scores = {
            'content_accuracy': self._eval_content(answer, ideal),
            'style_match': self._eval_style(answer, ideal),
            'helpfulness': self._eval_helpfulness(answer),
            'thai_language': self._eval_thai(answer),
            'emoji_usage': self._eval_emoji(answer)
        }
        
        # Weighted average
        total_score = sum(
            scores[k] * self.weights[k] 
            for k in scores
        )
        
        return total_score
    
    def _extract_answer(self, pred) -> str:
        """Extract answer from prediction"""
        if hasattr(pred, 'answer'):
            return pred.answer
        elif isinstance(pred, dict):
            return pred.get('answer', str(pred))
        return str(pred)
    
    def _eval_content(self, answer: str, ideal: str) -> float:
        """Evaluate content accuracy using token overlap"""
        # Tokenize and compare
        answer_tokens = set(answer.lower().split())
        ideal_tokens = set(ideal.lower().split())
        
        if not ideal_tokens:
            return 0.0
        
        overlap = len(answer_tokens & ideal_tokens)
        recall = overlap / len(ideal_tokens)
        precision = overlap / len(answer_tokens) if answer_tokens else 0
        
        # F1 score
        if recall + precision == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return min(f1, 1.0)
    
    def _eval_style(self, answer: str, ideal: str) -> float:
        """Evaluate style matching"""
        score = 0.0
        
        # Check for headers (**, ##)
        if '**' in ideal and '**' in answer:
            score += 0.3
        
        # Check for bullet points
        if ('•' in ideal or '-' in ideal) and ('•' in answer or '-' in answer):
            score += 0.3
        
        # Check for numbered lists
        if any(f"{i}." in ideal for i in range(1, 10)) and \
           any(f"{i}." in answer for i in range(1, 10)):
            score += 0.2
        
        # Check length similarity
        len_ratio = min(len(answer), len(ideal)) / max(len(answer), len(ideal), 1)
        if len_ratio > 0.5:
            score += 0.2
        
        return min(score, 1.0)
    
    def _eval_helpfulness(self, answer: str) -> float:
        """Evaluate helpfulness indicators"""
        score = 0.0
        
        # Has practical info
        practical_keywords = ['เวลา', 'ราคา', 'ค่า', 'บาท', 'โทร', 'เปิด', 'ปิด']
        if any(kw in answer for kw in practical_keywords):
            score += 0.3
        
        # Has follow-up question
        if '?' in answer or 'ไหม' in answer:
            score += 0.3
        
        # Has tips (💡, Tips, แนะนำ)
        if '💡' in answer or 'Tips' in answer or 'แนะนำ' in answer:
            score += 0.2
        
        # Reasonable length (not too short)
        if len(answer) > 100:
            score += 0.2
        
        return min(score, 1.0)
    
    def _eval_thai(self, answer: str) -> float:
        """Evaluate Thai language usage"""
        # Count Thai characters
        thai_chars = sum(1 for c in answer if '\u0E00' <= c <= '\u0E7F')
        total_chars = len(answer)
        
        if total_chars == 0:
            return 0.0
        
        thai_ratio = thai_chars / total_chars
        
        # Should be >50% Thai for Thai queries
        if thai_ratio > 0.5:
            return 1.0
        elif thai_ratio > 0.3:
            return 0.7
        elif thai_ratio > 0.1:
            return 0.3
        else:
            return 0.0
    
    def _eval_emoji(self, answer: str) -> float:
        """Evaluate emoji usage"""
        emoji_count = sum(1 for c in answer if ord(c) > 0x1F300)
        
        # Good range: 2-10 emojis
        if 2 <= emoji_count <= 10:
            return 1.0
        elif 1 <= emoji_count <= 15:
            return 0.7
        elif emoji_count > 0:
            return 0.3
        else:
            return 0.0


# ============================================================================
# 🚀 OPTIMIZER
# ============================================================================

class DSPyTourismOptimizer:
    """Advanced DSPy optimizer for tourism chatbot"""
    
    def __init__(
        self,
        search_pipeline: Optional[SearchPipeline] = None,
        save_dir: str = "optimized_models",
        use_real_retriever: bool = False  # ← เพิ่มนี้
    ):
        # SearchPipeline เป็น optional สำหรับ optimization
        # ไม่จำเป็นต้องมี OpenSearch ระหว่าง optimize (ถ้าใช้ Mock)
        self.search_pipeline = search_pipeline
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.use_real_retriever = use_real_retriever  # ← เก็บค่า
        
        self.evaluator = TourismEvaluator()
        
        # Setup DSPy
        self._setup_dspy()
    
    def _setup_dspy(self):
        """Setup DSPy with LLM"""
        logger.info(f"🔧 Setting up DSPy with {settings.agent_model}")
        
        # Get API key from settings
        api_key = settings.openai_api_key
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in settings")
        
        lm = dspy.LM(
            model=f"openai/{settings.agent_model}",
            api_key=api_key,  # ✅ เพิ่มบรรทัดนี้
            max_tokens=800,
            temperature=0.7
        )
        
        dspy.configure(lm=lm)
        logger.info("✅ DSPy configured")
    
    def create_retriever(self) -> Callable:
        """Create retriever function for DSPy"""
        
        if self.use_real_retriever:
            if not self.search_pipeline:
                logger.warning("⚠️  Real retriever requested but no SearchPipeline provided!")
                logger.warning("⚠️  Falling back to Mock retriever")
                return self._create_mock_retriever()
            
            logger.info("🔍 Using REAL retriever (OpenSearch required)")
            
            def retrieve(query: str, top_k: int = 5) -> Dict:
                try:
                    result = self.search_pipeline.search(
                        query=query,
                        top_k=top_k,
                        alpha=0.5
                    )
                    logger.info(f"   ✅ Retrieved {len(result.get('results', []))} real results")
                    return result
                except Exception as e:
                    logger.error(f"   ❌ Real retriever failed: {e}")
                    # Fallback to empty results
                    return {"results": [], "total": 0, "query": query}
            
            return retrieve
        else:
            logger.info("🎭 Using MOCK retriever (no OpenSearch needed)")
            return self._create_mock_retriever()
    
    def _create_mock_retriever(self) -> Callable:
        """Create mock retriever for optimization without OpenSearch"""
        def retrieve(query: str, top_k: int = 5) -> Dict:
            # Mock data สำหรับ optimization
            return {
                "results": [
                    {
                        "title": "Mock Tourist Attraction",
                        "content": f"This is mock content for query: {query}. Contains general tourism information about attractions, temples, beaches, and activities.",
                        "metadata": {
                            "location": "Bangkok",
                            "category": "Attraction",
                            "poi_name": "Sample Tourist Place"
                        }
                    }
                ],
                "total": 1,
                "query": query
            }
        return retrieve
    
    def prepare_examples(self) -> List:
        """Prepare training examples"""
        examples = []
        
        for ex in TOURISM_EXAMPLES:
            example = dspy.Example(
                question=ex["question"],
                ideal_answer=ex["ideal_answer"],
                metadata=ex.get("metadata", {})
            ).with_inputs("question")
            
            examples.append(example)
        
        logger.info(f"📚 Prepared {len(examples)} training examples")
        return examples
    
    def optimize_bootstrap(
        self,
        rag_module,
        train_examples: List,
        max_bootstrapped_demos: int = 3,
        max_labeled_demos: int = 3,
        num_candidate_programs: int = 10
    ):
        """Optimize using BootstrapFewShotWithRandomSearch"""
        
        logger.info("🎓 Starting Bootstrap optimization...")
        
        optimizer = BootstrapFewShotWithRandomSearch(
            metric=self.evaluator.evaluate,
            max_bootstrapped_demos=max_bootstrapped_demos,
            max_labeled_demos=max_labeled_demos,
            num_candidate_programs=num_candidate_programs,
            num_threads=1
        )
        
        optimized = optimizer.compile(
            student=rag_module,
            trainset=train_examples
        )
        
        logger.info("✅ Bootstrap optimization complete")
        return optimized
    
    def optimize_mipro(
        self,
        rag_module,
        train_examples: List,
        val_examples: Optional[List] = None,
        num_candidates: int = 10,
        init_temperature: float = 1.0
    ):
        """Optimize using MIPRO (More advanced)"""
        
        if not HAS_MIPRO:
            logger.warning("MIPRO not available in this DSPy version, using Bootstrap instead")
            return self.optimize_bootstrap(rag_module, train_examples)
        
        logger.info("🎓 Starting MIPRO optimization...")
        
        # Split train/val if not provided
        if val_examples is None:
            split = int(len(train_examples) * 0.8)
            val_examples = train_examples[split:]
            train_examples = train_examples[:split]
        
        try:
            optimizer = MIPRO(
                metric=self.evaluator.evaluate,
                num_candidates=num_candidates,
                init_temperature=init_temperature
            )
            
            optimized = optimizer.compile(
                student=rag_module,
                trainset=train_examples,
                valset=val_examples,
                requires_permission_to_run=False
            )
            
            logger.info("✅ MIPRO optimization complete")
            return optimized
            
        except Exception as e:
            logger.warning(f"MIPRO failed: {e}, falling back to Bootstrap")
            return self.optimize_bootstrap(rag_module, train_examples)
    
    def optimize_copro(
        self,
        rag_module,
        train_examples: List,
        val_examples: Optional[List] = None
    ):
        """Optimize using COPRO (Coordinate ascent prompt optimization)"""
        
        if not HAS_COPRO:
            logger.warning("COPRO not available in this DSPy version, using Bootstrap instead")
            return self.optimize_bootstrap(rag_module, train_examples)
        
        logger.info("🎓 Starting COPRO optimization...")
        
        # Split train/val if not provided
        if val_examples is None:
            split = int(len(train_examples) * 0.8)
            val_examples = train_examples[split:]
            train_examples = train_examples[:split]
        
        try:
            optimizer = COPRO(
                metric=self.evaluator.evaluate,
                verbose=True
            )
            
            optimized = optimizer.compile(
                student=rag_module,
                trainset=train_examples,
                valset=val_examples
            )
            
            logger.info("✅ COPRO optimization complete")
            return optimized
            
        except Exception as e:
            logger.warning(f"COPRO failed: {e}, falling back to Bootstrap")
            return self.optimize_bootstrap(rag_module, train_examples)
    
    def evaluate_model(
        self,
        model,
        test_examples: List
    ) -> Dict:
        """Evaluate model on test set"""
        
        logger.info(f"🧪 Evaluating on {len(test_examples)} examples...")
        
        scores = []
        results = []
        
        for ex in test_examples:
            try:
                pred = model(question=ex.question)
                score = self.evaluator.evaluate(ex, pred)
                
                scores.append(score)
                results.append({
                    'question': ex.question,
                    'prediction': self._extract_answer(pred),
                    'score': score
                })
                
            except Exception as e:
                logger.error(f"Evaluation error: {e}")
                scores.append(0.0)
        
        avg_score = np.mean(scores) if scores else 0.0
        
        logger.info(f"✅ Average score: {avg_score:.3f}")
        
        return {
            'average_score': avg_score,
            'scores': scores,
            'results': results
        }
    
    def _extract_answer(self, pred) -> str:
        """Extract answer from prediction"""
        if hasattr(pred, 'answer'):
            return pred.answer
        elif isinstance(pred, dict):
            return pred.get('answer', str(pred))
        return str(pred)
    
    def save_model(self, model, name: str, metrics: Dict):
        """Save optimized model with metadata"""
        
        save_path = self.save_dir / name
        save_path.mkdir(exist_ok=True)
        
        # Save model (เพิ่ม .json extension)
        model.save(str(save_path / "model.json"))
        
        # Save metadata
        metadata = {
            'name': name,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'config': {
                'agent_model': settings.agent_model,
                'embedding_model': settings.embedding_model,
                'reranker_model': settings.reranker_model
            }
        }
        
        with open(save_path / "metadata.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"💾 Model saved to: {save_path}")
    
    def run_full_optimization(
        self,
        method: str = "bootstrap"  # "bootstrap" or "mipro"
    ):
        """Run complete optimization pipeline"""
        
        print("\n" + "="*80)
        print("🌟 DSPy Tourism Chatbot Optimization")
        print("="*80 + "\n")
        
        # 1. Prepare data
        retriever = self.create_retriever()
        examples = self.prepare_examples()
        
        # Split train/test
        split = int(len(examples) * 0.8)
        train_examples = examples[:split]
        test_examples = examples[split:]
        
        logger.info(f"Train: {len(train_examples)}, Test: {len(test_examples)}")
        
        # 2. Create RAG module
        from app.dspy_modules.modules import RAGModule
        rag = RAGModule(retriever)
        
        # 3. Baseline evaluation
        print("\n📊 Baseline Evaluation...")
        baseline_metrics = self.evaluate_model(rag, test_examples)
        print(f"Baseline Score: {baseline_metrics['average_score']:.3f}")
        
        # 4. Optimize
        print(f"\n🎓 Optimizing with {method.upper()}...")
        
        if method == "mipro":
            optimized = self.optimize_mipro(rag, train_examples)
        elif method == "copro":
            optimized = self.optimize_copro(rag, train_examples)
        else:
            optimized = self.optimize_bootstrap(rag, train_examples)
        
        # 5. Evaluate optimized
        print("\n📊 Optimized Model Evaluation...")
        optimized_metrics = self.evaluate_model(optimized, test_examples)
        print(f"Optimized Score: {optimized_metrics['average_score']:.3f}")
        
        # 6. Compare
        improvement = optimized_metrics['average_score'] - baseline_metrics['average_score']
        print(f"\n✨ Improvement: {improvement:+.3f} ({improvement/baseline_metrics['average_score']*100:+.1f}%)")
        
        # 7. Save
        self.save_model(
            optimized,
            f"tourism_rag_{method}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            {
                'baseline': baseline_metrics['average_score'],
                'optimized': optimized_metrics['average_score'],
                'improvement': improvement
            }
        )
        
        print("\n✅ Optimization complete!")
        print(f"💾 Model saved to: {self.save_dir}")
        
        return optimized, optimized_metrics


# ============================================================================
# 🧪 TESTING & DEMO
# ============================================================================

def demo_optimized_model(model_path: str):
    """Demo the optimized model"""
    
    from app.dspy_modules.modules import RAGModule
    
    # Setup
    optimizer = DSPyTourismOptimizer()
    retriever = optimizer.create_retriever()
    
    # Load model (เพิ่ม .json ถ้าไม่มี)
    if not model_path.endswith(('.json', '.pkl')):
        model_path = f"{model_path}.json"
    
    rag = RAGModule(retriever)
    rag.load(model_path)
    
    # Test questions
    test_questions = [
        "วัดในกรุงเทพมีอะไรบ้าง",
        "ภูเก็ตมีชายหาดสวยไหม",
        "จากกรุงเทพไปเชียงใหม่ไปยังไง",
        "แนะนำที่เที่ยวงบน้อย",
        "ตอนนี้ไปทะเลดีไหม"
    ]
    
    print("\n" + "="*80)
    print("🧪 Testing Optimized Model")
    print("="*80 + "\n")
    
    for i, q in enumerate(test_questions, 1):
        print(f"\n{'─'*80}")
        print(f"Q{i}: {q}")
        print(f"{'─'*80}")
        
        result = rag(question=q)
        answer = result.get('answer', str(result))
        
        print(f"\nA: {answer}")
    
    print("\n" + "="*80)
    print("✅ Demo complete!")
    print("="*80 + "\n")


# ============================================================================
# 🎯 MAIN
# ============================================================================

def main():
    """Main entry point"""
    
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "--demo":
            # Demo mode
            if len(sys.argv) > 2:
                model_path = sys.argv[2]
                demo_optimized_model(model_path)
            else:
                print("Usage: python dspy_optimizer_system.py --demo <model_path>")
        
        elif command == "--method":
            # Specify optimization method
            method = sys.argv[2] if len(sys.argv) > 2 else "bootstrap"
            optimizer = DSPyTourismOptimizer()
            optimizer.run_full_optimization(method=method)
        
        else:
            print("Unknown command")
            print("Usage:")
            print("  python dspy_optimizer_system.py                    # Run optimization")
            print("  python dspy_optimizer_system.py --method mipro     # Use MIPRO")
            print("  python dspy_optimizer_system.py --demo <path>      # Demo model")
    
    else:
        # Default: run optimization
        optimizer = DSPyTourismOptimizer()
        optimizer.run_full_optimization(method="bootstrap")


if __name__ == "__main__":
    main()