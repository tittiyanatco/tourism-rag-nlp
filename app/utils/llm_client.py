# app/utils/llm_client.py
"""
LLM Client wrapper for OpenAI API
"""
from typing import List, Dict, Any, Optional
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Wrapper for LLM API calls"""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.agent_model
        self.client = None

        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=settings.openai_api_key)
            logger.info(f"LLM Client initialized with model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            self.client = None

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> str:
        """
        Send chat completion request

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response

        Returns:
            Generated text response
        """
        if self.client is None:
            raise RuntimeError("LLM Client not initialized")

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Chat completion failed: {e}")
            raise

    def generate(self, prompt: str, **kwargs) -> str:
        """Simple text generation from prompt"""
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, **kwargs)


__all__ = ["LLMClient"]
