"""
Index Tourism Data to OpenSearch
=================================
เพิ่มข้อมูลเข้า OpenSearch (ไม่ลบของเดิม)
"""

import sys
import os
import re
from glob import glob

from tourism_document_processor import HierarchicalTourismChunker
from opensearch_indexer import TourismOpenSearchIndexer


def main():
    if len(sys.argv) < 2:
        print("Usage: python index_to_opensearch.py <file1.md> [file2.md] ...")
        print("Example: python index_to_opensearch.py *.md")
        sys.exit(1)
    
    # รับไฟล์จาก arguments
    files = []
    for pattern in sys.argv[1:]:
        if '*' in pattern or '?' in pattern:
            files.extend(sorted(glob(pattern)))
        else:
            files.append(pattern)
    
    # กรองเฉพาะไฟล์ที่มีจริง
    files = [f for f in files if os.path.isfile(f)]
    
    if not files:
        print("❌ No files found!")
        sys.exit(1)
    
    print("=" * 80)
    print("🌏 INDEXING TO OPENSEARCH")
    print("=" * 80)
    print(f"\n📁 Files: {len(files)}")
    for f in files:
        print(f"   - {os.path.basename(f)}")
    
    # เชื่อมต่อ OpenSearch
    print("\n🔧 Connecting to OpenSearch...")
    indexer = TourismOpenSearchIndexer(
        host="localhost",
        port=9200,
        index_name="thai_tourism_full",
        embedding_model="intfloat/multilingual-e5-base"
    )
    
    # สร้าง index ถ้ายังไม่มี
    if not indexer.client.indices.exists(index="thai_tourism_full"):
        print("🆕 Creating index...")
        indexer.create_index(delete_if_exists=False)
    else:
        stats = indexer.get_index_stats()
        print(f"📊 Current: {stats['document_count']} documents")
    
    # สร้าง chunker
    chunker = HierarchicalTourismChunker(
        max_chunk_size=512,
        min_chunk_size=50,
        overlap=50
    )
    
    # Process แต่ละไฟล์
    print("\n" + "=" * 80)
    total_added = 0
    
    for i, filepath in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] {os.path.basename(filepath)}")
        
        # อ่านไฟล์
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # หา province จาก H1
        h1_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
        province = "Unknown"
        if h1_match:
            province = h1_match.group(1).strip()
            province = re.sub(r'THA\d+', '', province).strip()
        
        print(f"   🗺️  Province: {province}")
        
        # Chunk
        chunks = chunker.chunk_document(content, province=province)
        print(f"   ✂️  Chunks: {len(chunks)}")
        
        # Convert to dict
        chunks_data = [
            {
                'chunk_id': c.chunk_id,
                'content': c.content,
                'metadata': c.metadata,
                'token_count': c.token_count
            }
            for c in chunks
        ]
        
        # Index
        result = indexer.index_chunks_batch(chunks_data, batch_size=50)
        print(f"   ✅ Indexed: {result['success']}/{result['total']}")
        
        total_added += result['success']
    
    # สรุป
    print("\n" + "=" * 80)
    print("✅ DONE!")
    print("=" * 80)
    
    final_stats = indexer.get_index_stats()
    print(f"\n📊 Final Stats:")
    print(f"   - Total documents: {final_stats['document_count']}")
    print(f"   - Added this run: {total_added}")
    print(f"   - Index size: {final_stats['size_mb']} MB")
    print()


if __name__ == "__main__":
    main()