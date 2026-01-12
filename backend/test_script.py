from services.document_processor import ClinicalDocumentProcessor

text = """
FOLLOW-UP NOTE

CHIEF COMPLAINT: Diabetes management follow-up

CURRENT MEDICATIONS:
1. Metformin 1000mg PO BID
2. Glipizide 5mg PO daily
3. Lisinopril 20mg PO daily

LABORATORY RESULTS:
- HbA1c: 8.5% (previous 9.2%)
- Fasting glucose: 145 mg/dL
- Creatinine: 1.0 mg/dL

ASSESSMENT:
Type 2 Diabetes - improving but not at goal
"""

processor = ClinicalDocumentProcessor()

# Check what sections are found
sections = processor._split_by_sections(text)
print(f"Found {len(sections)} sections:\n")
for name, content in sections:
    print(f"Section: {name}")
    print(f"Content: {content[:100]}...")
    print(f"Length: {len(content)} chars\n")

# Check what chunks are created
chunks = processor.process_document(text, "test-debug")
print(f"\nCreated {len(chunks)} chunks:\n")
for i, chunk in enumerate(chunks, 1):
    print(f"Chunk {i}:")
    print(f"  Section: {chunk.metadata['section']}")
    print(f"  Content: {chunk.page_content[:150]}...")
    print()