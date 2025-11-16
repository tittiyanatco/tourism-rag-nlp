"""
Tourism Document Processor for Thai Tourism RAG
==============================================

เหตุผลการออกแบบ:
1. Hierarchical Chunking - เพราะข้อมูลท่องเที่ยวมี structure ชัดเจน (เขต > สถานที่)
2. Metadata Extraction - เพื่อให้ filter/search ได้แม่นยำขึ้น
3. Semantic Boundaries - แยก chunk ตามความหมาย ไม่ตัดกลางประโยค
4. Context Preservation - เก็บ overlap เพื่อไม่เสีย context
"""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json


@dataclass
class TourismChunk:
    """
    Data class สำหรับเก็บ chunk พร้อม metadata
    
    เหตุผล: ใช้ dataclass เพื่อ type safety และง่ายต่อการ serialize
    """
    content: str
    metadata: Dict
    chunk_id: str
    token_count: int


class TourismDocumentPreprocessor:
    """
    Preprocess tourism documents ก่อนส่งเข้า chunking
    
    เหตุผล: แยก preprocessing ออกมาเพื่อให้ทำงานได้เป็นขั้นตอน
    และ debug ง่าย
    """
    
    def __init__(self):
        # Patterns สำหรับ extract metadata
        self.patterns = {
            'district': r'##\s*เขต([ก-๙]+)',
            'poi_name': r'###\s*([ก-๙\s\(\)]+)',
            'phone': r'โทร\.?\s*([\d\s\-,]+)',
            'website': r'(www\.[^\s]+)',
            'hours': r'เวลา\s*([\d\.\-\s]+)\s*น\.',
            'price': r'ค่าเข้าชม\s*([\d,]+)\s*บาท',
            'address': r'อยู่ที่?(?:ถนน|เลขที่|หมู่)([^โทร]+)',
        }
    
    def clean_content(self, content: str) -> str:
        """
        ทำความสะอาด content
        
        เหตุผล:
        1. ลบ duplicate headers - ลด noise และ token ที่ไม่จำเป็น
        2. ลบ TOC artifacts - สารบัญไม่มีประโยชน์ใน RAG
        3. Clean table summaries - แปลงให้อ่านง่าย
        4. Remove metadata sections - footer ไม่เกี่ยวกับเนื้อหา
        """
        
        # 1. ลบ header ซ้ำ (บรรทัด 1-13)
        lines = content.split('\n')
        
        # หา index ของ header ซ้ำ
        duplicate_headers_end = 0
        for i, line in enumerate(lines[:20]):
            if line.strip() == '# สารบัญ':
                duplicate_headers_end = i
                break
        
        if duplicate_headers_end > 0:
            # เก็บแค่ header เดียว
            lines = ['# กรุงเทพมหานคร\n'] + lines[duplicate_headers_end:]
        
        content = '\n'.join(lines)
        
        # 2. ลบ section "สารบัญ" ที่เป็น table artifacts
        content = re.sub(
            r'# สารบัญ.*?(?=# [^#]|\Z)',
            '',
            content,
            flags=re.DOTALL
        )
        
        # 3. ลบ "สรุปแทนตาราง" sections
        content = re.sub(
            r'\*\*สรุปแทนตาราง.*?\n(?=\n|#)',
            '',
            content,
            flags=re.DOTALL
        )
        
        # 4. ลบ metadata section ท้ายเอกสาร
        # เริ่มจาก "# BANGKOK TOURIST MAP" เป็นต้นไป
        content = re.sub(
            r'# BANGKOK TOURIST MAP.*\Z',
            '',
            content,
            flags=re.DOTALL
        )
        
        # 5. ลบ section "ข้อแนะนำในการเที่ยวชม" (generic advice)
        content = re.sub(
            r'ข้อแนะนำในการเที่ยวชมวัด/พิพิธภัณฑ์/\s*โบราณสถาน.*?(?=# |\Z)',
            '',
            content,
            flags=re.DOTALL
        )
        
        # 6. Normalize whitespace
        content = re.sub(r'\n{3,}', '\n\n', content)  # เหลือแค่ 2 newlines สุด
        content = re.sub(r' +', ' ', content)  # ลบ space ซ้ำ
        content = content.strip()
        
        return content
    
    def extract_metadata_from_text(self, text: str) -> Dict:
        """
        Extract metadata จาก text ด้วย regex patterns
        
        เหตุผล: Metadata ช่วยให้ filter และ search แม่นยำขึ้น
        เช่น filter แค่เขตพระนคร หรือ filter ตามราคา
        """
        metadata = {}
        
        for key, pattern in self.patterns.items():
            match = re.search(pattern, text)
            if match:
                metadata[key] = match.group(1).strip()
        
        return metadata
    
    def preprocess(self, content: str) -> str:
        """
        Main preprocessing pipeline
        """
        content = self.clean_content(content)
        return content


class HierarchicalTourismChunker:
    """
    Hierarchical chunking strategy สำหรับ tourism documents
    
    เหตุผล:
    1. Tourism data มี natural hierarchy: Province > District > POI
    2. การเก็บ hierarchy ทำให้ search/filter ได้แม่นยำ
    3. แต่ละ level มีความยาวต่างกัน ต้อง handle แยก
    """
    
    def __init__(
        self,
        max_chunk_size: int = 512,
        min_chunk_size: int = 50,
        overlap: int = 50
    ):
        """
        Parameters:
        - max_chunk_size: 512 tokens เพราะ:
          * BERT-based models ทำงานดีที่ 512 tokens
          * ไม่ยาวเกินไป ทำให้ LLM จับใจความได้ง่าย
          * ไม่สั้นเกินไป ยังมี context เพียงพอ
        
        - min_chunk_size: 50 tokens เพราะ:
          * Chunk เล็กเกินไปไม่มี context เพียงพอ
          * ต้องการอย่างน้อย 1-2 ประโยค
        
        - overlap: 50 tokens เพราะ:
          * ป้องกัน context loss ที่ขอบ chunk
          * ไม่ overlap มากเกินไปจน redundant
        """
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap = overlap
        self.preprocessor = TourismDocumentPreprocessor()
    
    def estimate_tokens(self, text: str) -> int:
        """
        Rough token estimation
        
        เหตุผล: ใช้ word count x 1.3 เพราะ:
        - Thai tokenization ซับซ้อนกว่า English
        - Better to overestimate than underestimate
        - Real tokenizer จะ accurate กว่า แต่ช้ากว่า
        """
        # Thai: ~1.3 tokens per word (คำไทย 1 คำอาจเป็นหลาย tokens)
        words = len(text.split())
        return int(words * 1.3)
    
    def split_by_headers(self, content: str) -> List[Dict]:
        """
        แยก content ตาม markdown headers
        
        เหตุผล: Headers คือ natural semantic boundaries
        แต่ละ section มี topic เดียว
        """
        sections = []
        current_section = {
            'level': 0,
            'header': '',
            'content': '',
            'parent_header': ''
        }
        
        lines = content.split('\n')
        parent_headers = ['', '', '', '']  # Track parent headers for context
        
        for line in lines:
            # Check for headers
            header_match = re.match(r'^(#{1,4})\s+(.+)$', line)
            
            if header_match:
                # Save previous section
                if current_section['content'].strip():
                    sections.append(current_section.copy())
                
                # Start new section
                level = len(header_match.group(1))
                header_text = header_match.group(2).strip()
                
                # Update parent tracking
                parent_headers[level-1] = header_text
                
                current_section = {
                    'level': level,
                    'header': header_text,
                    'content': '',
                    'parent_header': parent_headers[level-2] if level > 1 else ''
                }
            else:
                current_section['content'] += line + '\n'
        
        # Don't forget last section
        if current_section['content'].strip():
            sections.append(current_section)
        
        return sections
    
    def semantic_split(
        self,
        text: str,
        max_size: int,
        overlap: int
    ) -> List[str]:
        """
        Split text ตาม semantic boundaries
        
        เหตุผล:
        1. Split ที่ paragraph breaks ก่อน (อย่าตัดกลางย่อหน้า)
        2. ถ้ายังยาวเกิน split ที่ sentence breaks
        3. Overlap เพื่อรักษา context ต่อเนื่อง
        """
        
        if self.estimate_tokens(text) <= max_size:
            return [text]
        
        chunks = []
        
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        
        current_chunk = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # ถ้าเพิ่ม para นี้แล้วไม่เกิน max_size
            test_chunk = current_chunk + "\n\n" + para if current_chunk else para
            
            if self.estimate_tokens(test_chunk) <= max_size:
                current_chunk = test_chunk
            else:
                # บันทึก current chunk
                if current_chunk:
                    chunks.append(current_chunk)
                
                # เริ่ม chunk ใหม่ด้วย para ปัจจุบัน
                # ถ้า para เดียวยาวเกิน ต้อง split ต่อ
                if self.estimate_tokens(para) > max_size:
                    # Split by sentences
                    sentences = re.split(r'([.!?]\s+)', para)
                    temp_chunk = ""
                    
                    for sent in sentences:
                        if self.estimate_tokens(temp_chunk + sent) <= max_size:
                            temp_chunk += sent
                        else:
                            if temp_chunk:
                                chunks.append(temp_chunk)
                            temp_chunk = sent
                    
                    if temp_chunk:
                        current_chunk = temp_chunk
                else:
                    current_chunk = para
        
        # บันทึก chunk สุดท้าย
        if current_chunk:
            chunks.append(current_chunk)
        
        # Add overlap
        overlapped_chunks = []
        for i, chunk in enumerate(chunks):
            if i > 0:
                # เอาท้าย chunk ก่อนหน้ามา overlap
                prev_words = chunks[i-1].split()[-overlap:]
                overlap_text = ' '.join(prev_words)
                chunk = overlap_text + '\n\n' + chunk
            
            overlapped_chunks.append(chunk)
        
        return overlapped_chunks
    
    def create_chunk_metadata(
        self,
        section: Dict,
        chunk_content: str,
        chunk_index: int,
        province: str = None
    ) -> Dict:
        """
        สร้าง metadata สำหรับแต่ละ chunk
        
        เหตุผล: Metadata ช่วยใน:
        1. Filtering - filter by district, category
        2. Ranking - boost relevant chunks
        3. Post-processing - จัด format output
        4. Analytics - วิเคราะห์ query patterns
        """
        
        # Extract metadata จาก content
        extracted = self.preprocessor.extract_metadata_from_text(chunk_content)
        
        # Build comprehensive metadata
        metadata = {
            'location': province or 'กรุงเทพมหานคร',
            'section_level': section['level'],
            'section_header': section['header'],
            'parent_section': section.get('parent_header', ''),
            'chunk_index': chunk_index,
            **extracted
        }
        
        # Infer category from header
        header = section['header'].lower()
        if 'เขต' in header:
            metadata['category'] = 'district'
            metadata['district'] = section['header'].replace('เขต', '').strip()
        elif any(word in header for word in ['วัด', 'พระ', 'วัง', 'โบราณสถาน']):
            metadata['category'] = 'temple_palace'
        elif any(word in header for word in ['พิพิธภัณฑ์', 'หอ', 'ศูนย์']):
            metadata['category'] = 'museum'
        elif any(word in header for word in ['สวน', 'อุทยาน', 'ธรรมชาติ']):
            metadata['category'] = 'park_nature'
        elif any(word in header for word in ['ห้าง', 'ตลาด', 'ร้าน']):
            metadata['category'] = 'shopping'
        elif any(word in header for word in ['การเดินทาง', 'รถ', 'เรือ']):
            metadata['category'] = 'transportation'
        else:
            metadata['category'] = 'general'
        
        return metadata
    
    def chunk_document(self, content: str, province: str = None) -> List[TourismChunk]:
        """
        Main chunking pipeline
        
        Process:
        1. Preprocess - clean up document
        2. Split by headers - natural sections
        3. Semantic split - handle long sections
        4. Create chunks with metadata
        
        เหตุผล: Pipeline ชัดเจน ทำให้ debug ง่าย และ maintain ได้
        """
        
        # Auto-detect province from H1 header if not provided
        if not province:
            h1_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
            if h1_match:
                province = h1_match.group(1).strip()
                # Clean up artifacts (THA5, THA10, etc.)
                province = re.sub(r'THA\d+', '', province)
                province = re.sub(r'[*_#]', '', province)  # Remove markdown
                province = province.strip()
        
        if not province:
            province = 'Unknown'
        
        # Step 1: Preprocess
        cleaned_content = self.preprocessor.preprocess(content)
        
        # Step 2: Split by headers
        sections = self.split_by_headers(cleaned_content)
        
        # Step 3: Process each section
        all_chunks = []
        chunk_counter = 0
        
        for section in sections:
            content = f"{section['header']}\n\n{section['content']}".strip()
            
            # Skip too short sections
            if self.estimate_tokens(content) < self.min_chunk_size:
                continue
            
            # Semantic split if needed
            if self.estimate_tokens(content) > self.max_chunk_size:
                sub_chunks = self.semantic_split(
                    content,
                    self.max_chunk_size,
                    self.overlap
                )
            else:
                sub_chunks = [content]
            
            # Create TourismChunk objects
            for i, chunk_text in enumerate(sub_chunks):
                chunk_text = chunk_text.strip()
                
                if not chunk_text or self.estimate_tokens(chunk_text) < self.min_chunk_size:
                    continue
                
                metadata = self.create_chunk_metadata(section, chunk_text, i, province=province)
                
                tourism_chunk = TourismChunk(
                    content=chunk_text,
                    metadata=metadata,
                    chunk_id=f"chunk_{chunk_counter:04d}",
                    token_count=self.estimate_tokens(chunk_text)
                )
                
                all_chunks.append(tourism_chunk)
                chunk_counter += 1
        
        return all_chunks


def demonstrate_chunking(file_path: str):
    """
    Demo function เพื่อแสดงการทำงานของ chunker
    """
    
    print("=" * 80)
    print("🏛️  THAI TOURISM DOCUMENT CHUNKING DEMO")
    print("=" * 80)
    
    # อ่านไฟล์
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print(f"\n📄 Original document:")
    print(f"   - Total lines: {len(content.split(chr(10)))}")
    print(f"   - Total characters: {len(content):,}")
    
    # สร้าง chunker
    chunker = HierarchicalTourismChunker(
        max_chunk_size=512,
        min_chunk_size=50,
        overlap=50
    )
    
    print(f"\n⚙️  Chunking configuration:")
    print(f"   - Max chunk size: {chunker.max_chunk_size} tokens")
    print(f"   - Min chunk size: {chunker.min_chunk_size} tokens")
    print(f"   - Overlap: {chunker.overlap} tokens")
    
    # Process
    print(f"\n🔄 Processing...")
    chunks = chunker.chunk_document(content)
    
    print(f"\n✅ Chunking completed!")
    print(f"   - Total chunks: {len(chunks)}")
    print(f"   - Avg tokens per chunk: {sum(c.token_count for c in chunks) / len(chunks):.1f}")
    
    # Statistics
    categories = {}
    for chunk in chunks:
        cat = chunk.metadata.get('category', 'unknown')
        categories[cat] = categories.get(cat, 0) + 1
    
    print(f"\n📊 Chunks by category:")
    for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
        print(f"   - {cat}: {count} chunks")
    
    # Show sample chunks
    print(f"\n📝 Sample chunks:\n")
    
    for i, chunk in enumerate(chunks[:3]):  # แสดง 3 chunks แรก
        print(f"\n{'─' * 80}")
        print(f"Chunk ID: {chunk.chunk_id}")
        print(f"Category: {chunk.metadata.get('category', 'N/A')}")
        print(f"Section: {chunk.metadata.get('section_header', 'N/A')}")
        print(f"Parent: {chunk.metadata.get('parent_section', 'N/A')}")
        print(f"Tokens: {chunk.token_count}")
        print(f"{'─' * 80}")
        print(chunk.content[:300] + "..." if len(chunk.content) > 300 else chunk.content)
    
    # Export to JSON for inspection
    output_file = "chunks_output.json"
    chunks_data = [
        {
            'chunk_id': c.chunk_id,
            'content': c.content,
            'metadata': c.metadata,
            'token_count': c.token_count
        }
        for c in chunks
    ]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Full chunks exported to: {output_file}")
    print(f"\n{'=' * 80}")


if __name__ == "__main__":
    # Run demo
    import sys
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = "/mnt/user-data/uploads/กร_งเทพมหานคร_TH_A5_cleaned_nl.md"
    
    demonstrate_chunking(file_path)