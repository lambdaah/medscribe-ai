# backend/services/document_processor.py
# Save this file as: backend\services\document_processor.py

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List, Tuple
import re
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClinicalDocumentProcessor:
    """
    Processes clinical documents with medical-aware chunking.
    Preserves clinical section context for better retrieval.
    """
    
    # Common clinical section headers
    CLINICAL_SECTIONS = [
        "CHIEF COMPLAINT",
        "HISTORY OF PRESENT ILLNESS",
        "PAST MEDICAL HISTORY",
        "PAST SURGICAL HISTORY",
        "MEDICATIONS",
        "CURRENT MEDICATIONS",
        "ALLERGIES",
        "SOCIAL HISTORY",
        "FAMILY HISTORY",
        "REVIEW OF SYSTEMS",
        "PHYSICAL EXAMINATION",
        "LABORATORY RESULTS",
        "LABORATORY DATA",
        "IMAGING STUDIES",
        "ASSESSMENT",
        "ASSESSMENT AND PLAN",
        "PLAN",
        "DISCHARGE MEDICATIONS",
        "DISCHARGE INSTRUCTIONS",
        "FOLLOW-UP",
        "IMPRESSION",
        "DIAGNOSIS",
        "PROCEDURE",
    ]
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 20
    ):
        """
        Initialize document processor.
        
        Args:
            chunk_size: Target size for each chunk (characters)
            chunk_overlap: Overlap between chunks to preserve context
            min_chunk_size: Minimum chunk size to keep
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )
    
    def process_document(
        self,
        text: str,
        doc_id: str,
        metadata: dict = None
    ) -> List[Document]:
        """
        Process a clinical document into chunks with metadata.
        
        Args:
            text: Raw document text
            doc_id: Unique document identifier
            metadata: Additional metadata to attach to chunks
            
        Returns:
            List of LangChain Document objects with metadata
        """
        logger.info(f"Processing document {doc_id}, length: {len(text)} chars")
        
        # Clean and preprocess text
        text = self._preprocess_text(text)
        
        # Split by clinical sections first
        sections = self._split_by_sections(text)
        logger.info(f"Found {len(sections)} clinical sections")
        
        # Chunk each section
        all_chunks = []
        for section_name, section_text in sections:
            if len(section_text.strip()) < 10:  # Only skip if truly empty
                continue
                
            # Split large sections into smaller chunks
            chunks = self.text_splitter.split_text(section_text)
            
            for i, chunk in enumerate(chunks):
                # Build metadata
                chunk_metadata = {
                    "doc_id": doc_id,
                    "section": section_name,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "chunk_size": len(chunk),
                }
                
                # Add any additional metadata
                if metadata:
                    chunk_metadata.update(metadata)
                
                # Create Document object
                doc = Document(
                    page_content=chunk,
                    metadata=chunk_metadata
                )
                all_chunks.append(doc)
        
        logger.info(f"Created {len(all_chunks)} chunks from document {doc_id}")
        return all_chunks
    
    def _preprocess_text(self, text: str) -> str:
        """
        Clean and normalize clinical text.
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Normalize section headers
        for section in self.CLINICAL_SECTIONS:
            # Make section headers consistent
            pattern = re.compile(rf'\b{re.escape(section)}:?\b', re.IGNORECASE)
            text = pattern.sub(f"\n\n{section}:\n", text)
        
        # Remove common artifacts
        text = text.replace('\r', '\n')
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def _split_by_sections(self, text: str) -> List[Tuple[str, str]]:
        """
        Split document by clinical section headers.
        
        Returns:
            List of (section_name, section_text) tuples
        """
        sections = []
        current_section = "PREAMBLE"
        current_text = []
        
        lines = text.split('\n')
        
        for line in lines:
            line_stripped = line.strip()
            line_upper = line_stripped.upper().rstrip(':')
            
            # Check if this line is a section header
            is_section_header = False
            for section in self.CLINICAL_SECTIONS:
                if line_upper.startswith(section):
                    # Save previous section
                    if current_text:
                        section_content = '\n'.join(current_text).strip()
                        if section_content:
                            sections.append((current_section, section_content))
                    
                    # Start new section
                    current_section = section
                    current_text = []
                    is_section_header = True
                    break
            
            if not is_section_header:
                current_text.append(line)
        
        # Save final section
        if current_text:
            section_content = '\n'.join(current_text).strip()
            if section_content:
                sections.append((current_section, section_content))
        
        return sections
    
    def extract_metadata(self, text: str) -> dict:
        """
        Extract common metadata from clinical documents.
        """
        metadata = {}
        
        # Extract dates (simple pattern)
        date_pattern = r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b'
        dates = re.findall(date_pattern, text[:500])  # Check first 500 chars
        if dates:
            metadata['document_date'] = dates[0]
        
        # Extract document type from common patterns
        doc_type_patterns = {
            'discharge_summary': r'\bdischarge\s+summary\b',
            'consultation': r'\bconsultation\b',
            'progress_note': r'\bprogress\s+note\b',
            'operative_report': r'\boperative\s+report\b',
            'history_physical': r'\bhistory\s+and\s+physical\b',
        }
        
        for doc_type, pattern in doc_type_patterns.items():
            if re.search(pattern, text[:1000], re.IGNORECASE):
                metadata['document_type'] = doc_type
                break
        
        return metadata


# Example usage
if __name__ == "__main__":
    # Test with sample text
    sample_text = """
    DISCHARGE SUMMARY
    
    Patient Name: John Doe
    Date: 01/15/2024
    
    CHIEF COMPLAINT:
    Chest pain and shortness of breath.
    
    HISTORY OF PRESENT ILLNESS:
    This is a 65-year-old male with a history of hypertension and 
    diabetes who presented to the ED with acute onset chest pain.
    
    MEDICATIONS:
    1. Lisinopril 10mg PO daily
    2. Metformin 500mg PO BID
    3. Aspirin 81mg PO daily
    
    PHYSICAL EXAMINATION:
    Vital signs stable. Heart regular rate and rhythm.
    Lungs clear to auscultation bilaterally.
    
    ASSESSMENT AND PLAN:
    Acute coronary syndrome ruled out. Likely musculoskeletal pain.
    Continue home medications. Follow up in 1 week.
    """
    
    processor = ClinicalDocumentProcessor()
    chunks = processor.process_document(
        text=sample_text,
        doc_id="test-001"
    )
    
    print(f"Created {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks, 1):
        print(f"\nChunk {i}:")
        print(f"Section: {chunk.metadata['section']}")
        print(f"Content: {chunk.page_content[:100]}...")