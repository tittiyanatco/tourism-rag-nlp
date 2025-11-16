"""
🇹🇭 Thai Tourism Guide - Premium UI
Beautiful Streamlit interface with dual-mode display
"""
import streamlit as st
import sys
from pathlib import Path
import json
import time
from datetime import datetime

# ===== FIX IMPORT PATHS =====
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

try:
    from app.complete_agent import CompleteTourismAgent
    from app.utils.logger import get_logger
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent))
    from app.complete_agent import CompleteTourismAgent
    from app.utils.logger import get_logger

logger = get_logger(__name__)

# Page config
st.set_page_config(
    page_title="🇹🇭 Thai Tourism AI Guide",
    page_icon="🏯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# 🎨 PREMIUM CSS STYLING
# ============================================================================

st.markdown("""
<style>
    /* Main container */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Header with Thai flag gradient */
    .main-header {
        font-size: 3.5rem;
        font-weight: 900;
        text-align: center;
        background: linear-gradient(90deg, #ED1C24, #FFFFFF, #2D2A7E);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 2rem 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 0;
    }
    
    .subtitle {
        text-align: center;
        font-size: 1.3rem;
        color: #555;
        margin-top: 0;
        padding-bottom: 1rem;
    }
    
    /* Mode indicator badges */
    .mode-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 25px;
        font-weight: bold;
        font-size: 0.9rem;
        margin: 0.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .mode-simple {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    .mode-agentic {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    
    /* Chat messages */
    .chat-message {
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 8px rgba(0,0,0,0.15);
        animation: slideIn 0.3s ease-out;
        position: relative;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: 20%;
    }
    
    .assistant-message {
        background: white;
        color: #333;
        margin-right: 20%;
        border-left: 5px solid #667eea;
    }
    
    .message-icon {
        font-size: 1.5rem;
        margin-right: 0.5rem;
    }
    
    .message-role {
        font-weight: bold;
        font-size: 1.1rem;
        margin-bottom: 0.5rem;
    }
    
    .message-content {
        font-size: 1rem;
        line-height: 1.6;
        white-space: pre-wrap;
    }
    
    .message-meta {
        font-size: 0.8rem;
        opacity: 0.7;
        margin-top: 0.5rem;
    }
    
    /* Source cards */
    .source-card {
        background: white;
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
    }
    
    .source-card:hover {
        border-color: #667eea;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.2);
        transform: translateY(-2px);
    }
    
    .source-title {
        font-weight: bold;
        color: #667eea;
        font-size: 1.1rem;
        margin-bottom: 0.5rem;
    }
    
    .source-meta {
        color: #666;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }
    
    .source-content {
        color: #444;
        line-height: 1.5;
    }
    
    /* Stats box */
    .stats-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    .stat-value {
        font-size: 2.5rem;
        font-weight: bold;
        display: block;
    }
    
    .stat-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    
    /* Input area */
    .stTextInput > div > div > input {
        border-radius: 25px;
        border: 2px solid #667eea;
        padding: 0.8rem 1.5rem;
        font-size: 1rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #764ba2;
        box-shadow: 0 0 0 0.2rem rgba(102, 126, 234, 0.25);
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 25px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.7rem 2rem;
        font-weight: bold;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        font-weight: bold;
    }
    
    /* Alert boxes */
    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE
# ============================================================================

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'agent' not in st.session_state:
    with st.spinner("🚀 กำลังเริ่มระบบ AI..."):
        try:
            st.session_state.agent = CompleteTourismAgent(verbose=False)
            st.success("✅ ระบบพร้อมใช้งาน!")
            time.sleep(1)
        except Exception as e:
            st.error(f"❌ ไม่สามารถเริ่มระบบได้: {e}")
            st.stop()

if 'show_sources' not in st.session_state:
    st.session_state.show_sources = True

if 'show_mode' not in st.session_state:
    st.session_state.show_mode = True

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def format_chat_message(role: str, content: str, response_time=None, mode=None):
    """Format chat message with beautiful styling"""
    css_class = "user-message" if role == "user" else "assistant-message"
    icon = "👤" if role == "user" else "🤖"
    role_name = "คุณ" if role == "user" else "ไกด์ AI"
    
    # Message container
    html = f"""
    <div class="chat-message {css_class}">
        <div class="message-role">
            <span class="message-icon">{icon}</span>
            {role_name}
        </div>
        <div class="message-content">{content}</div>
    """
    
    # Add meta info for assistant
    if role == "assistant" and (response_time or mode):
        meta = []
        if response_time:
            meta.append(f"⏱️ {response_time:.2f}s")
        if mode and st.session_state.show_mode:
            mode_emoji = "⚡" if mode == "simple" else "🤖"
            mode_text = "Simple RAG" if mode == "simple" else "Agentic RAG"
            meta.append(f"{mode_emoji} {mode_text}")
        html += f'<div class="message-meta">{" • ".join(meta)}</div>'
    
    html += "</div>"
    
    st.markdown(html, unsafe_allow_html=True)
    
    # 🆕 ลบส่วนแสดง sources ออกทั้งหมด
    # Sources จะไม่แสดงเลย


def show_mode_indicator(mode: str):
    """Show mode indicator badge"""
    if not st.session_state.show_mode:
        return
    
    if mode == "simple":
        st.markdown("""
        <div style="text-align: center; margin: 1rem 0;">
            <span class="mode-badge mode-simple">
                ⚡ Simple RAG Mode - ตอบรวดเร็ว
            </span>
        </div>
        """, unsafe_allow_html=True)
    elif mode == "agentic":
        st.markdown("""
        <div style="text-align: center; margin: 1rem 0;">
            <span class="mode-badge mode-agentic">
                🤖 Agentic RAG Mode - ใช้ Tools (พิกัด, ระยะทาง, รายละเอียด)
            </span>
        </div>
        """, unsafe_allow_html=True)


def show_stats():
    """Show statistics in sidebar"""
    agent = st.session_state.agent
    chat_count = len([m for m in st.session_state.chat_history if m['role'] == 'user'])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class="stats-box">
            <span class="stat-value">{chat_count}</span>
            <span class="stat-label">คำถามทั้งหมด</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        avg_time = 0
        times = [m.get('response_time', 0) for m in st.session_state.chat_history if m.get('response_time')]
        if times:
            avg_time = sum(times) / len(times)
        
        st.markdown(f"""
        <div class="stats-box">
            <span class="stat-value">{avg_time:.1f}s</span>
            <span class="stat-label">เวลาเฉลี่ย</span>
        </div>
        """, unsafe_allow_html=True)


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.markdown("""
    <h1 class="main-header">🇹🇭 Thai Tourism Guide AI 🏯</h1>
    <p class="subtitle">ไกด์ท่องเที่ยวไทยอัจฉริยะ • Powered by DSPy + OpenSearch + ReAct</p>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ การตั้งค่า")
        st.markdown("---")
        
        # Mode toggle
        st.markdown("### 🎯 โหมดการทำงาน")
        st.session_state.show_mode = st.checkbox("แสดงโหมดที่ใช้", value=True, help="แสดงว่าใช้ Simple หรือ Agentic RAG")
        
        # Display options
        st.markdown("### 🎨 การแสดงผล")
        # 🆕 ลบ checkbox แสดงแหล่งข้อมูลออก
        top_k = st.slider("จำนวนเอกสารอ้างอิง", 3, 10, 5)
        
        st.markdown("---")
        
        # Stats
        st.markdown("### 📊 สถิติ")
        show_stats()
        
        st.markdown("---")
        
        # Clear button
        if st.button("🗑️ ล้างประวัติ", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        
        st.markdown("---")
        
        # Example queries
        st.markdown("### 💡 ตัวอย่างคำถาม")
        
        with st.expander("⚡ Simple Queries", expanded=False):
            st.markdown("""
            - แนะนำวัดในกรุงเทพ
            - ชายหาดสวยๆ ภูเก็ต
            - เชียงใหม่มีที่เที่ยวอะไร
            """)
        
        with st.expander("🤖 Complex Queries (ใช้ Tools)", expanded=False):
            st.markdown("""
            - หาพิกัดวัดพระแก้ว
            - คำนวณระยะทางกรุงเทพไปภูเก็ต
            - บอกเวลาเปิด-ปิดวัดอรุณ
            """)
        
        st.markdown("---")
        st.markdown("### 🎓 About")
        st.caption("**NLP Course Project**")
        st.caption("Thai Tourism RAG System")
        st.caption("with Dual-Mode Architecture")
    
    # Main chat area
    if not st.session_state.chat_history:
        # Welcome message
        st.markdown("""
        <div style="text-align: center; padding: 3rem; color: #666;">
            <h2>👋 สวัสดีครับ!</h2>
            <p style="font-size: 1.2rem;">
                ผมคือไกด์ท่องเที่ยว AI พร้อมช่วยคุณค้นหาสถานที่ท่องเที่ยวในประเทศไทย<br/>
                ลองถามผมดูสิครับ! 😊
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Display chat history (ไม่ส่ง sources)
        for msg in st.session_state.chat_history:
            format_chat_message(
                msg['role'],
                msg['content'],
                msg.get('response_time'),
                msg.get('mode')
            )
    
    # Input area (fixed at bottom)
    st.markdown("---")
    
    col1, col2 = st.columns([5, 1])
    
    with col1:
        user_input = st.text_input(
            "พิมพ์คำถามของคุณ...",
            placeholder="เช่น: แนะนำวัดในกรุงเทพหน่อย 🏯",
            key="user_input",
            label_visibility="collapsed"
        )
    
    with col2:
        send_button = st.button("ส่ง 📤", use_container_width=True)
    
    # Process message
    if send_button and user_input:
        # Add user message
        st.session_state.chat_history.append({
            'role': 'user',
            'content': user_input,
            'timestamp': datetime.now().isoformat()
        })
        
        # Get response
        with st.spinner("🤔 กำลังคิด..."):
            start_time = time.time()
            
            try:
                agent = st.session_state.agent
                
                # Use chat method (supports dual-mode)
                if hasattr(agent, 'chat'):
                    result = agent.chat(user_input, use_history=False)
                    answer = result.get('response', '')
                    sources = result.get('sources', [])
                    mode = result.get('mode', 'unknown')
                
                # Fallback: simple_rag
                elif hasattr(agent, 'simple_rag'):
                    result = agent.simple_rag(user_input, top_k=top_k)
                    answer = result.get('answer', '')
                    sources = result.get('sources', result.get('results', []))
                    mode = 'simple'
                
                else:
                    answer = "❌ ไม่สามารถประมวลผลได้"
                    sources = []
                    mode = 'error'
                
                if not answer:
                    answer = "ขออภัย ไม่สามารถสร้างคำตอบได้"
                
                response_time = time.time() - start_time
                
                # Add assistant message
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': answer,
                    'sources': sources,
                    'response_time': response_time,
                    'mode': mode,
                    'timestamp': datetime.now().isoformat()
                })
                
            except Exception as e:
                error_msg = f"เกิดข้อผิดพลาด: {str(e)}"
                st.error(error_msg)
                logger.error(f"Chat error: {e}", exc_info=True)
                
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': error_msg,
                    'mode': 'error',
                    'timestamp': datetime.now().isoformat()
                })
        
        # Rerun to show new messages
        st.rerun()


if __name__ == "__main__":
    main()