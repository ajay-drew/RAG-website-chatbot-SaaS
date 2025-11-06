from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

from langchain.chains import RetrievalQA
from langchain.chains.question_answering import load_qa_chain
from langchain_community.llms import HuggingFacePipeline
from langchain_community.chat_models import ChatHuggingFace
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """Answer generation system using LangChain and open-source Hugging Face models."""
    
    def __init__(self, model_name: str = "google/flan-t5-base", use_gpu: bool = False):
        """
        Initialize the answer generator.
        
        Args:
            model_name: Name of the Hugging Face model to use
            use_gpu: Whether to use GPU for inference
        """
        self.model_name = model_name
        self.use_gpu = use_gpu
        
        # Initialize the Hugging Face pipeline
        try:
            # Create pipeline directly
            device = 0 if use_gpu else -1
            hf_pipeline = pipeline(
                "text2text-generation",
                model=model_name,
                device=device,
                max_length=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
            
            # Create LangChain LLM from Hugging Face pipeline
            self.llm = HuggingFacePipeline(pipeline=hf_pipeline)
            
            logger.info(f"Successfully loaded Hugging Face model: {model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load Hugging Face model {model_name}: {e}")
            # Fallback to a simpler approach
            self.llm = None
        
        # Create a custom prompt template for question answering
        self.prompt_template = PromptTemplate(
            template="""You are a helpful AI assistant that answers questions based on the provided context.

Context information:
{context}

Question: {question}

Instructions:
1. Answer the question based ONLY on the context provided above.
2. If the context doesn't contain enough information to answer the question, say "I don't have enough information to answer this question based on the provided context."
3. Be concise but comprehensive in your answer.
4. If you find relevant information, cite the source when possible.
5. If the question is not related to the context, politely explain that you can only answer questions about the provided context.

Answer:""",
            input_variables=["context", "question"]
        )
        
        # Create the QA chain
        self.qa_chain = load_qa_chain(
            llm=self.llm,
            chain_type="stuff",
            prompt=self.prompt_template
        )
    
    def generate_answer(
        self, 
        question: str, 
        documents: List[Dict], 
        max_context_length: int = 4000
    ) -> str:
        """
        Generate an answer based on the question and retrieved documents.
        
        Args:
            question: The user's question
            documents: List of retrieved documents with metadata
            max_context_length: Maximum length of context to use
            
        Returns:
            Generated answer as a string
        """
        try:
            if not documents:
                return "I don't have any relevant information to answer your question. Please try ingesting some content first."
            
            # If no LLM is available, return a simple summary
            if self.llm is None:
                return self._generate_simple_answer(question, documents)
            
            # Create context from documents
            context_parts = []
            for doc in documents[:3]:  # Use top 3 most relevant documents
                text = doc.get("text", "")
                title = doc.get("title", "No title")
                context_parts.append(f"{title}: {text}")
            
            context = " ".join(context_parts)
            
            # Create a simple prompt for the T5 model
            prompt = f"Question: {question} Context: {context} Answer:"
            
            # Generate answer using the LLM directly
            response = self.llm.invoke(prompt)
            answer = response.strip()
            
            # Clean up the answer
            if "Answer:" in answer:
                answer = answer.split("Answer:")[-1].strip()
            
            # Add source information if available
            if documents:
                sources = list(set([doc.get("source_url", "Unknown") for doc in documents]))
                if sources and len(sources) <= 3:  # Only show sources if not too many
                    answer += f"\n\n**Sources:** {', '.join(sources)}"
            
            logger.info(f"Generated answer for question: {question[:50]}...")
            return answer
            
        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            # Fallback to simple answer generation
            return self._generate_simple_answer(question, documents)
    
    def _generate_simple_answer(self, question: str, documents: List[Dict]) -> str:
        """
        Generate a simple answer without LLM when model is not available.
        
        Args:
            question: The user's question
            documents: List of retrieved documents
            
        Returns:
            Simple answer based on document content
        """
        if not documents:
            return "I don't have any relevant information to answer your question. Please try ingesting some content first."
        
        # Create a simple answer by combining relevant document snippets
        answer_parts = []
        sources = []
        
        for doc in documents[:3]:  # Use top 3 most relevant documents
            text = doc.get("text", "")
            source_url = doc.get("source_url", "Unknown")
            title = doc.get("title", "No title")
            similarity_score = doc.get("similarity_score", 0.0)
            
            if similarity_score > 0.5:  # Only include highly relevant documents
                answer_parts.append(f"Based on {title}: {text[:200]}{'...' if len(text) > 200 else ''}")
                sources.append(source_url)
        
        if answer_parts:
            answer = "Here's what I found:\n\n" + "\n\n".join(answer_parts)
            if sources:
                unique_sources = list(set(sources))
                answer += f"\n\n**Sources:** {', '.join(unique_sources)}"
            return answer
        else:
            return "I found some documents but they don't seem highly relevant to your question. Please try rephrasing your question or check the source documents below for more information."
    
    def generate_answer_with_sources(
        self, 
        question: str, 
        documents: List[Dict], 
        max_context_length: int = 4000
    ) -> Dict[str, any]:
        """
        Generate an answer with detailed source information.
        
        Args:
            question: The user's question
            documents: List of retrieved documents with metadata
            max_context_length: Maximum length of context to use
            
        Returns:
            Dictionary containing answer and source details
        """
        answer = self.generate_answer(question, documents, max_context_length)
        
        # Extract source information
        sources = []
        for doc in documents:
            source_info = {
                "url": doc.get("source_url", "Unknown"),
                "title": doc.get("title", "No title"),
                "similarity_score": doc.get("similarity_score", 0.0),
                "chunk_index": doc.get("chunk_index", 0)
            }
            sources.append(source_info)
        
        return {
            "answer": answer,
            "sources": sources,
            "total_sources": len(sources),
            "question": question
        }


# Global answer generator instance
_answer_generator: Optional[AnswerGenerator] = None


def get_answer_generator() -> AnswerGenerator:
    """Get or create the global answer generator instance."""
    global _answer_generator
    
    if _answer_generator is None:
        _answer_generator = AnswerGenerator()
    
    return _answer_generator


def generate_answer_for_query(
    question: str, 
    documents: List[Dict], 
    max_context_length: int = 4000
) -> str:
    """
    Generate an answer for a query using the global answer generator.
    
    Args:
        question: The user's question
        documents: List of retrieved documents
        max_context_length: Maximum context length
        
    Returns:
        Generated answer
    """
    generator = get_answer_generator()
    return generator.generate_answer(question, documents, max_context_length)


def generate_answer_with_sources_for_query(
    question: str, 
    documents: List[Dict], 
    max_context_length: int = 4000
) -> Dict[str, any]:
    """
    Generate an answer with sources for a query.
    
    Args:
        question: The user's question
        documents: List of retrieved documents
        max_context_length: Maximum context length
        
    Returns:
        Dictionary with answer and source information
    """
    generator = get_answer_generator()
    return generator.generate_answer_with_sources(question, documents, max_context_length)


# Example usage and testing
def test_answer_generator():
    """Test the answer generator with sample data."""
    try:
        # Sample documents
        sample_docs = [
            {
                "text": "Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data.",
                "source_url": "https://example.com/ml-intro",
                "title": "Introduction to Machine Learning",
                "similarity_score": 0.95,
                "chunk_index": 1
            },
            {
                "text": "Deep learning uses neural networks with multiple layers to process complex patterns in data.",
                "source_url": "https://example.com/deep-learning",
                "title": "Deep Learning Fundamentals",
                "similarity_score": 0.87,
                "chunk_index": 2
            }
        ]
        
        # Test question
        question = "What is machine learning?"
        
        print("Testing answer generator with Hugging Face model...")
        print("Note: This will download the model on first run (may take a few minutes)")
        
        # Generate answer (will use simple fallback if model fails to load)
        generator = AnswerGenerator(model_name="google/flan-t5-base", use_gpu=False)
        answer = generator.generate_answer(question, sample_docs)
        
        print(f"Question: {question}")
        print(f"Answer: {answer}")
        
        # Test with sources
        result = generator.generate_answer_with_sources(question, sample_docs)
        print(f"Answer with sources: {result}")
        
        print("Answer generator test completed successfully")
        
    except Exception as e:
        print(f"Answer generator test failed: {e}")
        print("This is expected if the model fails to download. The system will use a simple fallback.")


if __name__ == "__main__":
    test_answer_generator()
