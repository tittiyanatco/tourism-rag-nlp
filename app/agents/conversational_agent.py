"""
Conversational agent with context management
"""
from typing import List, Dict, Optional
from datetime import datetime
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from app.utils.logger import get_logger

logger = get_logger(__name__)


class ConversationMemory:
    """Manage conversation history"""
    
    def __init__(self, max_history: int = 10):
        """
        Initialize conversation memory
        
        Args:
            max_history: Maximum number of turns to keep
        """
        self.max_history = max_history
        self.history: List[Dict] = []
        self.metadata: Dict = {}
    
    def add_turn(
        self,
        user_message: str,
        agent_response: str,
        metadata: Optional[Dict] = None
    ):
        """
        Add conversation turn
        
        Args:
            user_message: User message
            agent_response: Agent response
            metadata: Optional metadata
        """
        turn = {
            "timestamp": datetime.now().isoformat(),
            "user": user_message,
            "agent": agent_response,
            "metadata": metadata or {}
        }
        
        self.history.append(turn)
        
        # Keep only recent history
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def get_history(self, last_n: Optional[int] = None) -> List[Dict]:
        """
        Get conversation history
        
        Args:
            last_n: Get last N turns (None = all)
            
        Returns:
            Conversation history
        """
        if last_n:
            return self.history[-last_n:]
        return self.history
    
    def clear(self):
        """Clear conversation history"""
        self.history = []
        self.metadata = {}
        logger.info("Conversation history cleared")
    
    def format_history(self, last_n: int = 5) -> str:
        """
        Format history for prompt
        
        Args:
            last_n: Number of recent turns
            
        Returns:
            Formatted history string
        """
        history = self.get_history(last_n)
        
        if not history:
            return ""
        
        formatted = []
        for turn in history:
            formatted.append(f"User: {turn['user']}")
            formatted.append(f"Assistant: {turn['agent']}")
        
        return "\n".join(formatted)


class ConversationalAgent:
    """Agent with conversation management"""
    
    def __init__(
        self,
        react_agent,
        memory: Optional[ConversationMemory] = None
    ):
        """
        Initialize conversational agent
        
        Args:
            react_agent: ReAct agent instance
            memory: Conversation memory
        """
        self.react_agent = react_agent
        self.memory = memory or ConversationMemory()
        
        logger.info("Conversational agent initialized")
    
    def chat(
        self,
        message: str,
        use_history: bool = True
    ) -> Dict:
        """
        Process chat message
        
        Args:
            message: User message
            use_history: Whether to use conversation history
            
        Returns:
            Agent response
        """
        logger.info(f"💬 User: {message}")
        
        # Augment query with history
        if use_history:
            history_context = self.memory.format_history(last_n=3)
            if history_context:
                augmented_query = f"Previous conversation:\n{history_context}\n\nCurrent question: {message}"
            else:
                augmented_query = message
        else:
            augmented_query = message
        
        # Run ReAct agent
        result = self.react_agent.run(augmented_query)
        
        # Extract answer
        if result["success"]:
            answer = result["answer"]
        else:
            answer = "ขอโทษครับ ไม่สามารถหาคำตอบได้ในขณะนี้"
        
        # Save to memory
        self.memory.add_turn(
            user_message=message,
            agent_response=answer,
            metadata={
                "success": result["success"],
                "iterations": len(result["trace"])
            }
        )
        
        logger.info(f"🤖 Agent: {answer[:100]}...")
        
        return {
            "message": message,
            "response": answer,
            "success": result["success"],
            "trace": result.get("trace", [])
        }
    
    def reset(self):
        """Reset conversation"""
        self.memory.clear()
        logger.info("Conversation reset")


# Export
__all__ = [
    'ConversationMemory',
    'ConversationalAgent'
]