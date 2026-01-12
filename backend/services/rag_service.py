# backend/services/rag_service.py

from typing import List, Dict, Optional
import json
import logging
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClinicalRAGService:
    """
    RAG service for clinical information extraction.
    Combines retrieval from vector store with LLM generation.
    """
    
    def __init__(
        self,
        vector_store,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.0,
        use_local_model: bool = False
    ):
        """
        Initialize RAG service.
        
        Args:
            vector_store: ClinicalVectorStore instance
            model_name: LLM model name
            temperature: LLM temperature (0 for deterministic)
            use_local_model: Whether to use local model (future: fine-tuned Phi-3)
        """
        self.vector_store = vector_store
        self.use_local_model = use_local_model
        
        if not use_local_model:
            self.llm = ChatOpenAI(
                model=model_name,
                temperature=temperature,
            )
            logger.info(f"Initialized RAG with {model_name}")
        else:
            # Placeholder for future fine-tuned model
            logger.info("Local model not yet implemented, falling back to API")
            self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        # Define extraction prompt template
        self.extraction_prompt = PromptTemplate(
            input_variables=["context", "query"],
            template="""You are a medical information extraction specialist. Extract information from clinical documents with high accuracy.

CLINICAL DOCUMENT CONTEXT:
{context}

USER QUERY:
{query}

INSTRUCTIONS:
1. Extract ONLY information explicitly stated in the context above
2. Preserve exact medical terminology, dosages, and measurements
3. If information is not found in the context, respond with "Information not found in provided context"
4. Include the document section where each piece of information was found
5. For medications: include drug name, dose, route, and frequency
6. For diagnoses: include full diagnosis name and any ICD codes if mentioned
7. For lab results: include test name, value, and units

OUTPUT FORMAT (strict JSON):
{{
    "findings": [
        {{
            "type": "medication|diagnosis|lab|procedure|other",
            "value": "exact text from document",
            "section": "document section name",
            "confidence": "high|medium|low",
            "details": "any additional relevant details"
        }}
    ],
    "summary": "brief natural language summary of findings",
    "sections_searched": ["list of sections that were searched"]
}}

Respond ONLY with valid JSON. Do not include any text before or after the JSON object.

RESPONSE:"""
        )
    
    def extract_information(
        self,
        query: str,
        doc_id: Optional[str] = None,
        top_k: int = 5,
        section_filter: Optional[str] = None
    ) -> Dict:
        """
        Extract clinical information using RAG pipeline.
        
        Args:
            query: User's information extraction query
            doc_id: Optional document ID to search within
            top_k: Number of chunks to retrieve
            section_filter: Optional section name to filter by
            
        Returns:
            Dictionary with findings, summary, and metadata
        """
        logger.info(f"Processing query: '{query[:100]}...'")
        
        # Step 1: Retrieve relevant chunks
        try:
            results = self.vector_store.similarity_search(
                query=query,
                k=top_k,
                doc_id=doc_id,
                section=section_filter
            )
        except Exception as e:
            logger.error(f"Retrieval error: {str(e)}")
            return {
                "error": "Failed to retrieve relevant document chunks",
                "details": str(e)
            }
        
        if not results:
            return {
                "findings": [],
                "summary": "No relevant information found in document",
                "sections_searched": [],
                "retrieved_chunks": 0
            }
        
        # Step 2: Assemble context from retrieved chunks
        context = self._assemble_context(results)
        sections_searched = list(set([r["section"] for r in results]))
        
        # Step 3: Generate prompt
        prompt = self.extraction_prompt.format(
            context=context,
            query=query
        )
        
        # Step 4: LLM inference
        try:
            response = self.llm.invoke(prompt)
            response_text = response.content
        except Exception as e:
            logger.error(f"LLM inference error: {str(e)}")
            return {
                "error": "Failed to generate response from LLM",
                "details": str(e),
                "retrieved_chunks": len(results)
            }
        
        # Step 5: Parse JSON response
        try:
            result = self._parse_llm_response(response_text)
            
            # Add metadata
            result["retrieved_chunks"] = len(results)
            result["retrieval_scores"] = [
                {"section": r["section"], "similarity": round(r["similarity"], 3)}
                for r in results
            ]
            result["sections_searched"] = sections_searched
            
            logger.info(f"Successfully extracted {len(result.get('findings', []))} findings")
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {str(e)}")
            return {
                "error": "Failed to parse LLM response",
                "raw_response": response_text[:500],
                "retrieved_chunks": len(results)
            }
    
    def batch_extract(
        self,
        queries: List[str],
        doc_id: str,
        top_k: int = 5
    ) -> List[Dict]:
        """
        Extract multiple types of information in one pass.
        
        Args:
            queries: List of extraction queries
            doc_id: Document ID to search within
            top_k: Number of chunks per query
            
        Returns:
            List of results for each query
        """
        logger.info(f"Batch extraction: {len(queries)} queries for doc {doc_id}")
        
        results = []
        for query in queries:
            result = self.extract_information(
                query=query,
                doc_id=doc_id,
                top_k=top_k
            )
            results.append({
                "query": query,
                "result": result
            })
        
        return results
    
    def _assemble_context(self, results: List[Dict]) -> str:
        """
        Combine retrieved chunks into formatted context.
        """
        context_parts = []
        
        for i, result in enumerate(results, 1):
            section = result.get("section", "UNKNOWN")
            content = result.get("content", "")
            similarity = result.get("similarity", 0)
            
            context_parts.append(
                f"--- SECTION: {section} (Relevance: {similarity:.2f}) ---\n{content}\n"
            )
        
        return "\n".join(context_parts)
    
    def _parse_llm_response(self, response_text: str) -> Dict:
        """
        Parse LLM response, handling various formats.
        """
        # Remove markdown code blocks if present
        response_text = response_text.strip()
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        
        response_text = response_text.strip()
        
        # Parse JSON
        return json.loads(response_text)
    
    def summarize_document(
        self,
        doc_id: str,
        max_length: int = 500
    ) -> Dict:
        """
        Generate a summary of the entire document.
        """
        # Retrieve diverse chunks using a broad query
        results = self.vector_store.similarity_search(
            query="overall summary clinical findings",
            k=10,
            doc_id=doc_id
        )
        
        if not results:
            return {
                "summary": "Document not found or empty",
                "error": "No chunks retrieved"
            }
        
        # Get unique sections
        sections = {}
        for result in results:
            section = result["section"]
            if section not in sections:
                sections[section] = result["content"]
        
        # Create summary context
        context = "\n\n".join([f"**{s}**:\n{c[:300]}" for s, c in sections.items()])
        
        summary_prompt = f"""Summarize this clinical document in {max_length} characters or less.

DOCUMENT EXCERPTS:
{context}

Provide a concise summary covering:
1. Patient presentation
2. Key findings
3. Primary diagnoses
4. Treatment plan

SUMMARY:"""
        
        response = self.llm.invoke(summary_prompt)
        
        return {
            "summary": response.content,
            "sections_included": list(sections.keys()),
            "chunks_used": len(results)
        }


# Example usage
if __name__ == "__main__":
    print("RAG Service initialized. Requires OpenAI API key in .env file.")
    print("To test, run the full pipeline with: python test_rag_pipeline.py")