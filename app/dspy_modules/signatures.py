"""
DSPy signatures for tourism RAG (Improved version)
"""
import dspy


class QueryRewrite(dspy.Signature):
    """
    Rewrite user query for better semantic retrieval.

    The goal is not only to translate the user's query into English,
    but to expand it with related terms, synonyms, and contextual keywords
    about Thai tourism — such as locations, activities, and experience types.
    The rewritten query should preserve the user's intent while making it
    more searchable in a hybrid search engine.
    """

    query = dspy.InputField(desc="User's original question about travel or tourism in Thailand")
    context = dspy.InputField(desc="Conversation or topic context if any", default="")

    rewritten_query = dspy.OutputField(desc=(
        "A fully expanded and keyword-rich English search query "
        "that includes synonyms, related attractions, activity types, and relevant context "
        "(e.g., 'Chiang Mai temples, old city, mountain viewpoints, cultural attractions')."
    ))


class RetrievalQuery(dspy.Signature):
    """
    Generate a concise optimized search query from the rewritten query or question.

    This module focuses on distilling the main intent from the rewritten query
    into a form suitable for vector search / BM25 retrieval.
    """

    question = dspy.InputField(desc="User's question or rewritten query about Thai tourism")
    search_query = dspy.OutputField(desc=(
        "Compact English search query containing key tourism keywords for retrieval "
        "(e.g., 'eco tourism Chiang Mai nature trails waterfalls Thailand')."
    ))


class AnswerGeneration(dspy.Signature):
    """
    Generate a detailed, structured, and friendly Thai-language answer
    summarizing the retrieved information.
    """

    question = dspy.InputField(desc="User's question")
    context = dspy.InputField(desc="Retrieved or relevant information snippets")

    answer = dspy.OutputField(desc="""\
คำตอบภาษาไทยแบบมีโครงสร้าง ชัดเจน เป็นธรรมชาติ และใช้โทนภาษามิตรภาพ เช่น:

ตามที่คุณถาม "[question]"

คำตอบ:
ผมขอแนะนำสถานที่ท่องเที่ยวที่น่าสนใจดังนี้:

1. 🌸 [ชื่อสถานที่ 1] - [คำอธิบาย 1 บรรทัด]
- [รายละเอียดเพิ่มเติม]
- [ข้อมูลที่น่าสนใจ]

2. 🏛️ [ชื่อสถานที่ 2] - [คำอธิบาย]
- [รายละเอียด]
- [ข้อมูล]

3. 🙏 [ชื่อสถานที่ 3] - [คำอธิบาย]
- [รายละเอียด]

💡 เหมาะสำหรับ: [คำแนะนำ / กลุ่มนักท่องเที่ยวเป้าหมาย] 😊

MUST be written entirely in Thai and sound natural and friendly.
""")


class IntentClassification(dspy.Signature):
    """Classify the intent of the user's query for routing to appropriate module."""

    query = dspy.InputField(desc="User query text")
    intent = dspy.OutputField(
        desc="Intent category such as: search, recommendation, comparison, information, other"
    )
    confidence = dspy.OutputField(desc="Confidence score between 0 and 1")


class ToolSelection(dspy.Signature):
    """Select the most appropriate tool or retriever based on user intent and context."""

    query = dspy.InputField(desc="User query text")
    available_tools = dspy.InputField(desc="List of available retrievers/tools")
    selected_tool = dspy.OutputField(desc="Chosen tool name")
    parameters = dspy.OutputField(desc="Tool parameters as a JSON string")
    reasoning = dspy.OutputField(desc="Reasoning for why this tool was selected")


class ResponseSynthesis(dspy.Signature):
    """Compose the final conversational response from tool results."""

    question = dspy.InputField(desc="Original question")
    tool_results = dspy.InputField(desc="Raw results from tools or retrievers")
    conversation_history = dspy.InputField(desc="Previous conversation context", default="")
    response = dspy.OutputField(desc="Friendly, informative Thai response suitable for the user")


__all__ = [
    'QueryRewrite',
    'RetrievalQuery',
    'AnswerGeneration',
    'IntentClassification',
    'ToolSelection',
    'ResponseSynthesis'
]
