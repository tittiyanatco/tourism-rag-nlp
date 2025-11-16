"""
DSPy configuration and setup
"""
import dspy
from typing import Optional
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DSPyConfig:
    """DSPy configuration"""
    
    def __init__(
        self,
        model_name: str = "gpt-4o",
        api_key: Optional[str] = None,
        max_tokens: int = 1000,
        temperature: float = 0.7
    ):
        """
        Initialize DSPy config
        
        Args:
            model_name: LLM model name
            api_key: API key (optional, uses env var if not provided)
            max_tokens: Maximum tokens
            temperature: Temperature
        """
        self.model_name = model_name
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
    
    def setup(self):
        """Setup DSPy with LLM"""
        logger.info(f"🔧 Setting up DSPy with {self.model_name}")
        
        # Configure LLM - ใช้ dspy.LM แทน
        lm = dspy.LM(
            model=f"openai/{self.model_name}",
            api_key=self.api_key,
            max_tokens=self.max_tokens,
            temperature=self.temperature
        )
        
        # Configure DSPy
        dspy.configure(lm=lm)
        
        logger.info("✅ DSPy configured successfully")
        return lm


# Export
__all__ = ['DSPyConfig']