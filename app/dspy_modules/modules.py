"""
DSPy modules for tourism RAG pipeline (Enhanced version)
- integrated QueryRewrite step before RetrievalQuery
- compatible with DSPy optimizer and existing pipeline
"""
import dspy
from typing import List, Dict, Any
import sys
from pathlib import Path

# ให้ import ภายในแพ็กเกจได้สะดวก (utils, dspy_modules, ฯลฯ)
sys.path.append(str(Path(__file__).parent.parent))

from app.utils.logger import get_logger
from dspy_modules.signatures import (
    QueryRewrite,
    RetrievalQuery,
    AnswerGeneration,
    IntentClassification,
    ToolSelection,
    ResponseSynthesis
)

logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Query Rewriter
# -----------------------------------------------------------------------------
class QueryRewriter(dspy.Module):
    """Rewrite user query into enriched, keyword-expanded English query"""

    def __init__(self):
        super().__init__()
        self.rewrite = dspy.ChainOfThought(QueryRewrite)

    def forward(self, query: str, context: str = ""):
        """Rewrite query using LLM"""
        result = self.rewrite(query=query, context=context)
        return result.rewritten_query


# -----------------------------------------------------------------------------
# Intent Classifier
# -----------------------------------------------------------------------------
class IntentClassifier(dspy.Module):
    """Intent classification module"""

    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(IntentClassification)

    def forward(self, query: str) -> Dict[str, Any]:
        """Classify intent"""
        result = self.classify(query=query)
        return {
            "intent": result.intent,
            "confidence": result.confidence,
        }


# -----------------------------------------------------------------------------
# Tool Selector
# -----------------------------------------------------------------------------
class ToolSelector(dspy.Module):
    """Tool selection module"""

    def __init__(self):
        super().__init__()
        self.select = dspy.ChainOfThought(ToolSelection)

    def forward(self, query: str, available_tools: List[str]) -> Dict[str, Any]:
        """Select best tool"""
        tools_str = ", ".join(available_tools)
        result = self.select(query=query, available_tools=tools_str)

        return {
            "tool": result.selected_tool,
            "parameters": result.parameters,
            "reasoning": result.reasoning,
        }


# -----------------------------------------------------------------------------
# RAG Module (main)
# -----------------------------------------------------------------------------
class RAGModule(dspy.Module):
    """Complete RAG module with rewriting, retrieval, and answer generation (clean log version)"""

    def __init__(self, retriever):
        """
        Initialize RAG module

        Args:
            retriever: Retrieval function/class that accepts (query: str, top_k: int) -> dict | str
        """
        super().__init__()
        self.retriever = retriever

        # ✨ Query rewriting + retrieval chain
        self.query_rewriter = dspy.ChainOfThought(QueryRewrite)
        self.generate_query = dspy.ChainOfThought(RetrievalQuery)
        self.generate_answer = dspy.ChainOfThought(AnswerGeneration)

    def forward(self, question: str, top_k: int = 5) -> dspy.Prediction:
        """Execute full RAG pipeline (clean output)"""
        print("\n" + "=" * 90)
        print(f"🧭  RAG Processing Question: {question}")
        print("=" * 90)

        # 1️⃣ Rewrite Query (ภาษาไทย → enriched English)
        rewrite_result = self.query_rewriter(query=question, context="")
        rewritten_query = rewrite_result.rewritten_query.strip()
        print(f"🪄  Rewritten Query:\n   {rewritten_query}\n")

        # 2️⃣ Generate optimized search query จาก rewritten_query
        query_result = self.generate_query(question=rewritten_query)
        search_query = query_result.search_query.strip()
        print(f"🔍  Optimized Search Query:\n   {search_query}\n")

        # 3️⃣ Retrieve context
        retrieved = self.retriever(search_query, top_k=top_k)

        if isinstance(retrieved, dict) and "results" in retrieved:
            context_parts = [
                f"[{r.get('province','')}] {r.get('content','')}".strip()
                for r in retrieved["results"]
            ]
            context = "\n\n".join(context_parts)
        else:
            context = str(retrieved)

        # 4️⃣ Generate answer
        answer_result = self.generate_answer(question=question, context=context)
        answer = answer_result.answer.strip()

        # 🩵 สรุปผลลัพธ์ให้อ่านสวยใน console
        print("📘  Final Output Summary")
        print("-" * 90)
        print(f"🔹 Original Question : {question}")
        print(f"🔹 Rewritten Query   : {rewritten_query}")
        print(f"🔹 Optimized Query   : {search_query}")
        print("-" * 90)

        # 🔁 Return prediction (for programmatic use)
        return dspy.Prediction(
            question=question,
            rewritten_query=rewritten_query,
            search_query=search_query,
            context=context,
            answer=answer,
        )


# -----------------------------------------------------------------------------
# Agentic RAG (optional advanced version)
# -----------------------------------------------------------------------------
class AgenticRAG(dspy.Module):
    """Agentic RAG with tool selection and response synthesis"""

    def __init__(self, tool_registry):
        """
        Initialize agentic RAG

        Args:
            tool_registry: Tool registry instance
        """
        super().__init__()
        self.tool_registry = tool_registry
        self.intent_classifier = IntentClassifier()
        self.tool_selector = ToolSelector()
        self.response_synthesizer = dspy.ChainOfThought(ResponseSynthesis)

    def forward(self, question: str, conversation_history: str = "") -> dspy.Prediction:
        """Execute agentic RAG pipeline"""
        logger.info(f"🤖 Agentic RAG: {question}")

        # 1️⃣ Classify intent
        intent_result = self.intent_classifier(query=question)
        logger.info(f"Intent: {intent_result['intent']}")

        # 2️⃣ Select tool
        available_tools = self.tool_registry.list_tools()
        tool_result = self.tool_selector(query=question, available_tools=available_tools)
        logger.info(f"Selected tool: {tool_result['tool']}")
        logger.info(f"Reasoning: {tool_result['reasoning']}")

        # 3️⃣ Execute tool safely
        try:
            import json
            params = json.loads(tool_result["parameters"]) if tool_result.get("parameters") else {}
            tool_output = self.tool_registry.execute(tool_result["tool"], **params)
            tool_results_str = json.dumps(tool_output, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Tool execution error: {e}")
            tool_results_str = f"Error: {str(e)}"

        # 4️⃣ Synthesize final response
        response_result = self.response_synthesizer(
            question=question,
            tool_results=tool_results_str,
            conversation_history=conversation_history
        )

        # 5️⃣ Return
        return dspy.Prediction(
            question=question,
            intent=intent_result,
            selected_tool=tool_result["tool"],
            tool_reasoning=tool_result["reasoning"],
            response=response_result.response
        )


# -----------------------------------------------------------------------------
# Export modules
# -----------------------------------------------------------------------------
__all__ = [
    "QueryRewriter",
    "IntentClassifier",
    "ToolSelector",
    "RAGModule",
    "AgenticRAG",
]
