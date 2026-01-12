# test_rag_pipeline.py
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from services.document_processor import ClinicalDocumentProcessor
from services.vector_store import ClinicalVectorStore
import time

print("=" * 60)
print("MedScribe AI - RAG Pipeline Test")
print("=" * 60)

# Sample clinical text
sample_text = """
DISCHARGE SUMMARY

Patient: John Doe
Date: 01/15/2024

CHIEF COMPLAINT:
Chest pain and shortness of breath.

HISTORY OF PRESENT ILLNESS:
65-year-old male with history of hypertension and diabetes 
presented to ED with acute onset chest pain radiating to left arm.
Pain started 2 hours prior to arrival.

MEDICATIONS:
1. Lisinopril 10mg PO daily - for hypertension
2. Metformin 500mg PO BID - for type 2 diabetes
3. Atorvastatin 40mg PO QHS - for hyperlipidemia
4. Aspirin 81mg PO daily - for cardiovascular protection

ALLERGIES:
No known drug allergies (NKDA)

PHYSICAL EXAMINATION:
Vitals: BP 145/90, HR 88, RR 16, Temp 98.6F
General: Alert and oriented, mild distress
Cardiovascular: Regular rate and rhythm, no murmurs
Respiratory: Clear to auscultation bilaterally
Extremities: No edema

LABORATORY DATA:
- Troponin I: 0.01 ng/mL (normal)
- CK-MB: 2.5 ng/mL (normal)
- BNP: 45 pg/mL (normal)
- HbA1c: 7.2% (elevated)
- LDL: 145 mg/dL (elevated)
- Creatinine: 1.1 mg/dL (normal)

IMAGING STUDIES:
Chest X-ray: No acute infiltrates or effusions. Heart size normal.
EKG: Normal sinus rhythm, no ST changes.

ASSESSMENT AND PLAN:
1. Chest pain - Acute coronary syndrome ruled out with negative 
   troponins and normal EKG. Likely musculoskeletal etiology.
   - Continue aspirin
   - Nitroglycerin as needed for pain
   - Follow up with cardiology in 1 week

2. Type 2 Diabetes Mellitus - Suboptimal control with HbA1c 7.2%
   - Continue Metformin 500mg BID
   - Dietary counseling
   - Follow up with endocrinology

3. Hypertension - Controlled on current regimen
   - Continue Lisinopril 10mg daily
   - Home blood pressure monitoring

4. Hyperlipidemia - LDL elevated at 145
   - Increase Atorvastatin to 80mg daily
   - Repeat lipid panel in 6 weeks

DISCHARGE MEDICATIONS:
1. Lisinopril 10mg PO daily
2. Metformin 500mg PO BID
3. Atorvastatin 80mg PO QHS (INCREASED from 40mg)
4. Aspirin 81mg PO daily
5. Nitroglycerin 0.4mg SL as needed for chest pain

FOLLOW-UP:
- Cardiology in 1 week
- Primary care in 2 weeks
- Endocrinology in 4 weeks

PATIENT INSTRUCTIONS:
- Monitor blood pressure at home daily
- Check blood glucose twice daily
- Call 911 if chest pain recurs
- Low-fat, diabetic diet
"""

print("\n[1/4] Initializing services...")
try:
    processor = ClinicalDocumentProcessor()
    vector_store = ClinicalVectorStore()
    print("✓ Services initialized successfully")
except Exception as e:
    print(f"✗ Failed to initialize services: {e}")
    sys.exit(1)

print("\n[2/4] Processing document...")
try:
    start = time.time()
    chunks = processor.process_document(sample_text, "discharge-001")
    elapsed = time.time() - start
    print(f"✓ Created {len(chunks)} chunks in {elapsed:.2f}s")
    
    # Show chunk details
    print("\nChunk breakdown by section:")
    sections = {}
    for chunk in chunks:
        section = chunk.metadata['section']
        sections[section] = sections.get(section, 0) + 1
    
    for section, count in sections.items():
        print(f"  - {section}: {count} chunk(s)")
except Exception as e:
    print(f"✗ Failed to process document: {e}")
    sys.exit(1)

print("\n[3/4] Indexing in vector store...")
try:
    start = time.time()
    vector_store.index_documents(chunks)
    elapsed = time.time() - start
    print(f"✓ Indexed successfully in {elapsed:.2f}s")
except Exception as e:
    print(f"✗ Failed to index documents: {e}")
    sys.exit(1)

print("\n[4/4] Testing retrieval...")
print("\n" + "=" * 60)

# Test queries
queries = [
    "What medications is the patient taking?",
    "What were the lab results?",
    "What is the patient's diagnosis?",
    "What are the follow-up instructions?"
]

try:
    for i, query in enumerate(queries, 1):
        print(f"\nQuery {i}: {query}")
        print("-" * 60)
        
        results = vector_store.similarity_search(
            query=query,
            doc_id="discharge-001",
            k=2
        )
        
        if not results:
            print("  No results found")
            continue
        
        for j, result in enumerate(results, 1):
            print(f"\n  Result {j}:")
            print(f"    Section: {result['section']}")
            print(f"    Similarity: {result['similarity']:.3f}")
            content_preview = result['content'][:200].replace('\n', ' ')
            print(f"    Content: {content_preview}...")
except Exception as e:
    print(f"✗ Failed during retrieval: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✅ RAG Pipeline Test Complete!")
print("=" * 60)
print("\nYour RAG system is working! Core components:")
print("✓ Document processing (clinical-aware chunking)")
print("✓ Vector embeddings (semantic search)")
print("✓ Retrieval pipeline (finding relevant chunks)")
print("\nNext steps:")
print("1. Test the FastAPI server: uvicorn api.main:app --reload")
print("2. Open Swagger UI: http://localhost:8000/docs")
print("3. Upload and query documents via API")