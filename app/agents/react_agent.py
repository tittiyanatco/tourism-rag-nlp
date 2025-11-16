"""
ReAct (Reasoning + Acting) Agent
Implements the ReAct pattern for step-by-step reasoning
"""
from typing import List, Dict, Optional, Any
import re
import sys
import json
from pathlib import Path

# ปรับ path ให้ตรงโครงสร้างโปรเจกต์ของคุณ (ไฟล์นี้อยู่ใน app/agents/)
sys.path.append(str(Path(__file__).parent.parent))
from app.utils.logger import get_logger
from agents.tools import ToolRegistry

logger = get_logger(__name__)


class ReActAgent:
    """ReAct agent with thought-action-observation loop"""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm_client,
        max_iterations: int = 5,
        verbose: bool = True
    ):
        """
        Initialize ReAct agent

        Args:
            tool_registry: Tool registry
            llm_client: LLM client for reasoning
            max_iterations: Maximum reasoning iterations
            verbose: Whether to print reasoning steps
        """
        self.tool_registry = tool_registry
        self.llm_client = llm_client
        self.max_iterations = max_iterations
        self.verbose = verbose

        logger.info("ReAct agent initialized")

    def _create_prompt(self, query: str, history: List[Dict]) -> str:
        """
        Create ReAct prompt
        """
        tools_desc = self.tool_registry.get_tools_description()

        prompt = f"""You are a helpful Thai tourism assistant using the ReAct (Reasoning + Acting) approach.

Available Tools:
{tools_desc}

Instructions:
1. Think step-by-step about how to answer the question.
2. Use tools when needed to gather information.
3. If a tool Observation includes a successful result list or a useful summary text, summarize in Thai and provide a Final Answer immediately (do NOT call the same tool again with the same parameters).
4. Keep the answer concise and useful for a traveler.

Format your response as:
Thought: [Your reasoning about what to do next]
Action: [Tool name]
Action Input: {{"param1": "value1", "param2": "value2"}}

OR if you have enough information:
Thought: [Your final reasoning]
Final Answer: [Complete answer to the user in Thai]

User Question: {query}

Begin!
"""
        if history:
            prompt += "\n\nPrevious interactions:\n"
            for item in history[-3:]:
                prompt += f"\n{item}"
        return prompt

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """
        Parse LLM response to extract thought, action, and input
        """
        result = {
            "thought": "",
            "action": None,
            "action_input": {},
            "final_answer": None
        }

        # Thought
        thought_match = re.search(
            r'Thought:\s*(.+?)(?=\n(?:Action|Final Answer):|$)',
            response, re.DOTALL | re.IGNORECASE
        )
        if thought_match:
            result["thought"] = thought_match.group(1).strip()

        # Final Answer
        final_match = re.search(
            r'Final Answer:\s*(.+)',
            response, re.DOTALL | re.IGNORECASE
        )
        if final_match:
            result["final_answer"] = final_match.group(1).strip()
            return result

        # Action
        action_match = re.search(r'Action:\s*([\w\-]+)', response, re.IGNORECASE)
        if action_match:
            result["action"] = action_match.group(1).strip()

        # Action Input
        input_match = re.search(
            r'Action Input:\s*(\{.+?\})',
            response, re.DOTALL | re.IGNORECASE
        )
        if input_match:
            try:
                result["action_input"] = json.loads(input_match.group(1))
            except json.JSONDecodeError:
                logger.warning("Failed to parse action input as JSON")

        return result

    def _summarize_results(self, observation: Dict[str, Any], limit: int = 5) -> str:
        """Create a short Thai summary from tool observation dict."""
        results = observation.get("results") or []
        lines = [f"พบ {len(results)} สถานที่ที่น่าสนใจ:"]
        for i, r in enumerate(results[:limit], 1):
            title = r.get("title") or r.get("name") or "ไม่ทราบชื่อ"
            prov  = r.get("province") or "-"
            cat   = r.get("category") or "-"
            lines.append(f"{i}. {title} • {prov} • {cat}")
        extra = observation.get("text")
        if extra and isinstance(extra, str):
            lines.append("")
            lines.append(extra.strip())
        return "\n".join(lines)

    def run(self, query: str) -> Dict[str, Any]:
        """
        Run ReAct agent loop
        """
        logger.info(f"🤖 ReAct Agent started for query: {query}")

        history: List[Dict[str, Any]] = []
        trace: List[Dict[str, Any]] = []
        last_calls = set()  # ป้องกันเรียก tool ซ้ำ args เดิม ๆ

        for iteration in range(self.max_iterations):
            logger.info(f"Iteration {iteration + 1}/{self.max_iterations}")

            # Create prompt
            prompt = self._create_prompt(query, history)

            # Get LLM response
            try:
                llm_response = self.llm_client.generate(prompt)
            except Exception as e:
                logger.error(f"LLM generation failed: {e}")
                return {"success": False, "error": str(e), "trace": trace}

            # Parse response
            parsed = self._parse_response(llm_response)

            step: Dict[str, Any] = {
                "iteration": iteration + 1,
                "thought": parsed["thought"],
                "action": parsed["action"],
                "action_input": parsed["action_input"]
            }

            if self.verbose:
                print(f"\n{'='*60}")
                print(f"Iteration {iteration + 1}")
                print(f"{'='*60}")
                print(f"💭 Thought: {parsed['thought']}")

            # Final answer already
            if parsed["final_answer"]:
                step["final_answer"] = parsed["final_answer"]
                trace.append(step)
                if self.verbose:
                    print(f"✅ Final Answer: {parsed['final_answer']}")
                logger.info("ReAct agent completed successfully")
                return {"success": True, "answer": parsed["final_answer"], "trace": trace}

            # No action → ลองสรุปจาก observation ล่าสุด
            if not parsed["action"]:
                logger.info("No action parsed; trying to finalize from last observation if available")
                if history and isinstance(history[-1].get("observation"), dict):
                    obs = history[-1]["observation"]
                    if obs.get("status") == "ok" and (obs.get("results") or obs.get("text")):
                        answer = self._summarize_results(obs)
                        trace.append(step)
                        return {"success": True, "answer": answer, "trace": trace}
                trace.append(step)
                continue

            # Avoid duplicate tool calls with same params
            sig = (parsed["action"], json.dumps(parsed["action_input"], sort_keys=True, ensure_ascii=False))
            if sig in last_calls:
                logger.info("Duplicate tool call detected; finalizing from previous observation if possible")
                if history and isinstance(history[-1].get("observation"), dict):
                    obs = history[-1]["observation"]
                    if obs.get("status") == "ok" and (obs.get("results") or obs.get("text")):
                        answer = self._summarize_results(obs)
                        trace.append(step)
                        return {"success": True, "answer": answer, "trace": trace}
                trace.append(step)
                return {"success": False, "error": "No progress from repeated action", "trace": trace}
            last_calls.add(sig)

            # Execute action
            if self.verbose:
                print(f"🔧 Action: {parsed['action']}")
                print(f"📝 Input: {parsed['action_input']}")

            try:
                observation = self.tool_registry.execute(
                    parsed["action"],
                    **parsed["action_input"]
                )
                step["observation"] = observation

                if self.verbose:
                    preview = observation if not isinstance(observation, dict) else json.dumps(observation, ensure_ascii=False)[:400]
                    print(f"👁️ Observation: {preview}...")

                # ✅ Heuristic: ถ้า tool สำเร็จและมี results/text → ตอบเลย
                if isinstance(observation, dict):
                    status = observation.get("status")
                    results = observation.get("results") or []
                    text = observation.get("text") or ""
                    if status == "ok" and (results or text):
                        final_answer = self._summarize_results(observation)
                        logger.info("✅ Found valid tool result, finalizing answer")
                        trace.append(step)
                        return {"success": True, "answer": final_answer, "trace": trace}

                # เก็บ observation สำหรับรอบถัดไป
                history.append({
                    "thought": parsed["thought"],
                    "action": parsed["action"],
                    "observation": observation
                })

            except Exception as e:
                step["observation"] = f"Error: {str(e)}"
                logger.error(f"Tool execution failed: {e}")
                if self.verbose:
                    print(f"❌ Error: {str(e)}")

            trace.append(step)

        # Max iterations reached → สรุปจาก observation ล่าสุดถ้าเป็นไปได้
        logger.warning("Max iterations reached without final answer")
        if history and isinstance(history[-1].get("observation"), dict):
            obs = history[-1]["observation"]
            if obs.get("status") == "ok" and (obs.get("results") or obs.get("text")):
                answer = self._summarize_results(obs)
                return {"success": True, "answer": answer, "trace": trace}

        return {"success": False, "error": "Max iterations reached", "trace": trace}


# Export
__all__ = ['ReActAgent']
