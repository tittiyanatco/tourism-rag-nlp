# app/complete_agent.py
"""
Complete Tourism Agent with Dual-Mode:
- Simple RAG: Fast, optimized with DSPy
- Agentic RAG: Complex queries with ReAct + Tools
"""
from typing import Dict, Optional, List
import re
from app.utils.config import settings
from app.utils.logger import get_logger
from app.retrieval.search_pipeline import SearchPipeline
from app.agents.tools import TourismTools
from app.agents.react_agent import ReActAgent
from app.agents.conversational_agent import ConversationalAgent, ConversationMemory
from app.utils.llm_client import LLMClient
from app.dspy_modules.modules import RAGModule
import dspy

logger = get_logger(__name__)

class CompleteTourismAgent:
    """
    Complete Tourism Agent with Dual-Mode System:
    - Auto-detects query complexity
    - Simple queries → DSPy RAG (fast)
    - Complex queries → ReAct Agent + Tools (powerful)
    """
    
    def __init__(
        self,
        opensearch_host: Optional[str] = None,
        opensearch_port: Optional[int] = None,
        index_name: Optional[str] = None,
        verbose: bool = True,
    ):
        self.verbose = verbose
        logger.info("🚀 Initializing Complete Tourism Agent (Dual-Mode)...")
        
        # 0) Configure DSPy FIRST
        try:
            lm = dspy.LM(
                model=f"openai/{settings.agent_model}",
                api_key=settings.openai_api_key,
                max_tokens=800,
                temperature=0.7
            )
            dspy.configure(lm=lm)
            logger.info(f"✅ DSPy configured with {settings.agent_model}")
        except Exception as e:
            logger.error(f"❌ DSPy configuration failed: {e}")
        
        # 1) Retrieval pipeline
        self.search_pipeline = SearchPipeline(
            opensearch_host = opensearch_host or settings.opensearch_host,
            opensearch_port = opensearch_port or settings.opensearch_port,
            index_name      = index_name or settings.opensearch_index_name,
            embedding_model = settings.embedding_model,
            reranker_model  = settings.reranker_model,
            use_reranker    = settings.enable_reranking,
        )
        logger.info("✅ Search pipeline ready")
        
        # 2) DSPy RAG Module (Optimized)
        self.rag_module = None
        self.use_dspy = False
        try:
            # Retriever for DSPy
            def retriever(query: str, top_k: int = 5):
                res = self.search_pipeline.search(query=query, top_k=top_k, alpha=0.5)
                docs = res.get("results", [])
                contexts = []
                for d in docs:
                    text = (
                        d.get("content")
                        or d.get("snippet")
                        or (d.get("metadata") or {}).get("section_header")
                        or (d.get("metadata") or {}).get("poi_name")
                        or ""
                    )
                    if isinstance(text, str) and text.strip():
                        contexts.append(text.strip())
                return {"contexts": contexts, "query": query}

            # Load optimized model
            self.rag_module = RAGModule(retriever)
            model_path = "optimized_models/tourism_rag_bootstrap_20251108_081738/model.json"
            self.rag_module.load(model_path)
            self.use_dspy = True
            logger.info("✅ Loaded optimized DSPy RAG model")
        except Exception as e:
            logger.warning(f"⚠️ Could not load optimized DSPy model: {e}")
            logger.warning("⚠️ Will use ReAct agent as fallback")
        
        # 3) Tools + ReAct agent (for complex queries)
        self.tools = TourismTools(self.search_pipeline)
        self.llm_client = LLMClient(model_name=settings.agent_model)
        self.react_agent = ReActAgent(
            tool_registry=self.tools.registry,
            llm_client=self.llm_client,
            max_iterations=5,
            verbose=verbose,
        )
        logger.info("✅ ReAct agent ready")
        
        # 4) Conversation wrapper
        self.conv = ConversationalAgent(
            self.react_agent, memory=ConversationMemory(max_history=10)
        )
        
        logger.info("🎉 Dual-Mode Agent initialized!")
    
    # ========================================================================
    # 🆕 DUAL-MODE DETECTION
    # ========================================================================
    
    def is_complex_query(self, message: str) -> bool:
        """
        Detect if query needs tools (complex) or just RAG (simple)
        
        Complex patterns:
        - ระยะทาง / distance
        - พิกัด / coordinates / GPS
        - รายละเอียด / details (เวลา ราคา)
        - คำนวณ / calculate
        """
        patterns = [
            r'(ระยะทาง|ห่าง|ไกล|distance)',
            r'(พิกัด|coordinates|gps|lat|lon)',
            r'(เวลา.*(เปิด|ปิด|เข้า)|เปิด.*ปิด|(เปิด|ปิด).*เวลา)',  # เวลาเปิด-ปิด
            r'(ราคา.*(เข้า|ชม)|ค่า.*เข้า|ค่าใช้จ่าย)',  # ราคาเข้าชม
            r'(รายละเอียด|ข้อมูล.*เพิ่ม|details)',
            r'(คำนวณ|calculate)',
            r'(จาก.+ไป|จาก.+ถึง)',  # "จากกรุงเทพไปภูเก็ต"
            r'(โทร|เบอร์|ติดต่อ|contact)',  # เบอร์โทร
        ]
        
        message_lower = message.lower()
        for pattern in patterns:
            if re.search(pattern, message_lower):
                logger.info(f"🎯 Complex pattern detected: {pattern}")
                return True
        
        return False
    
    # ========================================================================
    # MAIN CHAT FUNCTION (with Dual-Mode)
    # ========================================================================
    
    def chat(self, message: str, use_history: bool = True) -> Dict:
        """
        Chat with auto mode selection
        
        Returns:
            {
                "success": bool,
                "message": str (original query),
                "response": str (answer),
                "mode": "simple" | "agentic" | "dspy_rag",
                "sources": list (optional)
            }
        """
        logger.info(f"💬 User: {message}")
        
        # 🆕 TEMPORARY: Force simple mode (agentic ยังมีปัญหา)
        # TODO: แก้ ReAct agent prompt ให้ดีกว่านี้
        logger.info("⚡ Forcing Simple RAG (agentic disabled temporarily)")
        return self._simple_mode(message)
        
        # Original code (comment out)
        # # Detect complexity
        # is_complex = self.is_complex_query(message)
        # 
        # if is_complex:
        #     return self._agentic_mode(message, use_history)
        # else:
        #     return self._simple_mode(message)
    
    def _simple_mode(self, message: str) -> Dict:
        """Simple RAG mode (fast, optimized with DSPy)"""
        logger.info("⚡ Mode: Simple RAG (DSPy)")
        
        # Use DSPy RAG
        if self.use_dspy and self.rag_module:
            try:
                # Get answer from DSPy
                result = self.rag_module(question=message)
                answer = result.answer if hasattr(result, 'answer') else str(result)
                
                # 🆕 Extract keywords from answer to find relevant sources
                # ดึงคำสำคัญจากคำตอบเพื่อหา sources ที่ตรง
                keywords = []
                if "วัดพระแก้ว" in answer:
                    keywords.append("วัดพระแก้ว")
                if "วัดโพธิ์" in answer or "วัดโพธ์" in answer:
                    keywords.append("วัดโพธิ์")
                if "วัดอรุณ" in answer:
                    keywords.append("วัดอรุณ")
                
                # Search for sources that match keywords
                sources = []
                if keywords:
                    # Search for each keyword
                    for keyword in keywords[:3]:  # Max 3
                        search_res = self.search_pipeline.search(query=keyword, top_k=1, alpha=0.5)
                        if search_res.get("results"):
                            sources.extend(search_res["results"][:1])
                else:
                    # Fallback: use original query
                    search_res = self.search_pipeline.search(query=message, top_k=3, alpha=0.5)
                    sources = search_res.get("results", [])
                
                return {
                    "success": True,
                    "message": message,
                    "response": answer,
                    "sources": sources[:3],  # Max 3 sources
                    "mode": "simple"
                }
            except Exception as e:
                logger.error(f"DSPy RAG failed: {e}")
        
        # Fallback: Basic search
        logger.info("Using basic search fallback")
        search_res = self.search_pipeline.search(query=message, top_k=5, alpha=0.5)
        results = search_res.get("results", [])
        
        if results:
            answer = f"พบข้อมูล {len(results)} รายการ:\n\n"
            for i, r in enumerate(results[:3], 1):
                title = r.get("title", "ไม่ทราบชื่อ")
                province = r.get("province", "")
                answer += f"{i}. {title}"
                if province:
                    answer += f" ({province})"
                answer += "\n"
        else:
            answer = "ขอโทษครับ ไม่พบข้อมูลที่ตรงกับคำถาม"
        
        return {
            "success": True,
            "message": message,
            "response": answer,
            "sources": results,
            "mode": "simple_fallback"
        }
    
    def _agentic_mode(self, message: str, use_history: bool = True) -> Dict:
        """Agentic RAG mode (ReAct + Tools)"""
        logger.info("🤖 Mode: Agentic RAG (with tools)")
        
        try:
            # Use ReAct agent
            if use_history:
                # Use conversational wrapper
                result = self.conv.chat(message=message, use_history=True)
            else:
                # Direct ReAct
                result = self.react_agent.run(message)
            
            # Extract answer
            answer = result.get("answer", result.get("response", ""))
            success = result.get("success", False)
            
            # 🆕 ถ้าไม่มีคำตอบหรือ error → fallback to simple mode
            if not answer or not success:
                logger.warning("⚠️ Agentic mode failed, falling back to simple mode")
                return self._simple_mode(message)
            
            # 🆕 เช็คว่าคำตอบสั้นผิดปกติ (น้อยกว่า 20 ตัวอักษร)
            if len(answer) < 20:
                logger.warning(f"⚠️ Answer too short ({len(answer)} chars), falling back")
                return self._simple_mode(message)
            
            return {
                "success": success,
                "message": message,
                "response": answer,
                "mode": "agentic",
                "trace": result.get("trace", [])
            }
            
        except Exception as e:
            logger.error(f"Agentic mode error: {e}")
            import traceback
            traceback.print_exc()
            
            # Fallback to simple mode
            logger.info("🔄 Falling back to simple mode...")
            return self._simple_mode(message)
    
    # ========================================================================
    # OTHER METHODS (keep existing functionality)
    # ========================================================================
    
    def simple_rag(self, question: str, top_k: int = 5, filters: Optional[Dict]=None) -> Dict:
        """Simple RAG with DSPy (backward compatibility)"""
        if self.use_dspy and self.rag_module:
            try:
                result = self.rag_module(question=question)
                answer = result.answer if hasattr(result, 'answer') else str(result)
                
                res = self.search_pipeline.search(query=question, top_k=top_k, alpha=0.5, filters=filters)
                
                return {
                    "success": True,
                    "question": question,
                    "answer": answer,
                    "sources": res.get("results", []),
                    "total_sources": len(res.get("results", []))
                }
            except Exception as e:
                logger.error(f"DSPy RAG error: {e}")
        
        # Fallback
        res = self.search_pipeline.search(query=question, top_k=top_k, alpha=0.5, filters=filters)
        contexts = [r["content"] for r in res.get("results", [])]
        if not contexts:
            return {
                "success": False,
                "question": question,
                "answer": "ไม่พบข้อมูล",
                "sources": [],
                "total_sources": 0
            }
        answer = (contexts[0])[:800]
        return {
            "success": True,
            "question": question,
            "answer": answer,
            "sources": res["results"],
            "total_sources": len(contexts)
        }

    def search_directly(self, query: str, top_k: int = 5, filters: Optional[Dict]=None) -> Dict:
        """Direct search (backward compatibility)"""
        return self.search_pipeline.search(query=query, top_k=top_k, alpha=0.5, filters=filters)

    def reset_conversation(self):
        """Reset conversation history"""
        self.conv.reset()

    def get_conversation_history(self) -> List[Dict]:
        """Get conversation history"""
        return self.conv.memory.get_history()

    def get_stats(self) -> Dict:
        """Get system stats"""
        return {
            "model": self.llm_client.model,
            "use_reranking": settings.enable_reranking,
            "opensearch_host": settings.opensearch_host,
            "opensearch_index": settings.opensearch_index_name,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "conversation_turns": len(self.get_conversation_history()),
            "dspy_optimized": self.use_dspy,
            "dual_mode": True  # 🆕
        }


if __name__ == "__main__":
    # Quick test
    agent = CompleteTourismAgent()
    
    print("\n" + "="*70)
    print("Test 1: Simple Query")
    print("="*70)
    result1 = agent.chat("แนะนำวัดในกรุงเทพ")
    print(f"Mode: {result1['mode']}")
    print(f"Response: {result1['response'][:150]}...")
    
    print("\n" + "="*70)
    print("Test 2: Complex Query")
    print("="*70)
    result2 = agent.chat("หาพิกัดวัดพระแก้ว")
    print(f"Mode: {result2['mode']}")
    print(f"Response: {result2['response'][:150]}...")
    
    print("\n✅ Tests complete!")