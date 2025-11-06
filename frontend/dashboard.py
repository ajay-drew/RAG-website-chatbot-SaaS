import streamlit as st
import requests
import json
import time
from typing import List, Dict, Any
import os

# Configure page
st.set_page_config(
    page_title="RAG SaaS Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:1141")
API_KEY = os.getenv("API_KEY", "demo_key")  # In production, get from auth

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .status-success {
        color: #28a745;
        font-weight: bold;
    }
    .status-error {
        color: #dc3545;
        font-weight: bold;
    }
    .status-processing {
        color: #ffc107;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions
def make_api_request(endpoint: str, method: str = "GET", data: Dict = None) -> Dict:
    """Make API request with error handling."""
    try:
        headers = {"Authorization": f"Bearer {API_KEY}"}
        
        if method == "GET":
            response = requests.get(f"{API_BASE_URL}{endpoint}", headers=headers)
        elif method == "POST":
            response = requests.post(f"{API_BASE_URL}{endpoint}", headers=headers, json=data)
        elif method == "DELETE":
            response = requests.delete(f"{API_BASE_URL}{endpoint}", headers=headers)
        
        response.raise_for_status()
        return response.json()
    
    except requests.exceptions.RequestException as e:
        st.error(f"API request failed: {str(e)}")
        return {"error": str(e)}

def check_api_health() -> bool:
    """Check if API is healthy."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 RAG SaaS Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Navigation")
        page = st.selectbox(
            "Choose a page",
            ["Overview", "Ingest URLs", "Chat with AI", "User Stats"]
        )
        
        st.header("API Status")
        if check_api_health():
            st.markdown('<p class="status-success">✅ API Connected</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="status-error">❌ API Disconnected</p>', unsafe_allow_html=True)
    
    # Main content based on selected page
    if page == "Overview":
        show_overview()
    elif page == "Ingest URLs":
        show_ingest_page()
    elif page == "Chat with AI":
        show_query_page()
    elif page == "User Stats":
        show_user_stats_page()

def show_overview():
    """Show overview dashboard."""
    st.header("📊 Overview")
    
    # Get user stats
    stats = make_api_request("/stats")
    
    if "error" not in stats:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Sites Used",
                stats.get("usage", {}).get("sites_used", 0),
                delta=None
            )
        
        with col2:
            st.metric(
                "Sites Remaining",
                stats.get("usage", {}).get("sites_remaining", 0),
                delta=None
            )
        
        with col3:
            st.metric(
                "Knowledge Chunks",
                stats.get("knowledge_base", {}).get("total_chunks", 0),
                delta=None
            )
        
        with col4:
            st.metric(
                "Index Size (MB)",
                stats.get("knowledge_base", {}).get("index_size_mb", 0),
                delta=None
            )
        
        # Usage progress
        st.subheader("📈 Usage Progress")
        sites_used = stats.get("usage", {}).get("sites_used", 0)
        monthly_limit = stats.get("usage", {}).get("monthly_limit", 5)
        progress = sites_used / monthly_limit
        st.progress(progress)
        st.caption(f"{sites_used}/{monthly_limit} sites used this month")
        
        # Knowledge base info
        st.subheader("🧠 Knowledge Base")
        kb_stats = stats.get("knowledge_base", {})
        if kb_stats.get("has_knowledge_base", False):
            st.success("✅ Knowledge base is ready")
            st.info(f"Index type: {kb_stats.get('index_type', 'Unknown')}")
            st.info(f"Vector dimension: {kb_stats.get('dimension', 'Unknown')}")
        else:
            st.warning("⚠️ No knowledge base found. Ingest some URLs to get started!")
    
    else:
        st.error("Failed to load user statistics")

def show_ingest_page():
    """Show URL ingestion page."""
    st.header("🕷️ Ingest URLs")
    
    # URL input
    st.subheader("Enter URLs to Crawl")
    urls_input = st.text_area(
        "URLs (one per line)",
        placeholder="https://example.com\nhttps://another-site.com",
        height=100
    )
    
    # Parse URLs
    urls = [url.strip() for url in urls_input.split('\n') if url.strip()]
    
    if urls:
        st.write(f"**{len(urls)} URLs to crawl:**")
        for i, url in enumerate(urls, 1):
            st.write(f"{i}. {url}")
    
    # Crawl options
    st.subheader("Crawl Options")
    col1, col2 = st.columns(2)
    
    with col1:
        max_depth = st.slider("Max Depth", 1, 5, 3)
        max_pages = st.slider("Max Pages", 10, 100, 50)
    
    with col2:
        timeout = st.slider("Timeout (seconds)", 10, 60, 15)
        respect_robots = st.checkbox("Respect robots.txt", value=True)
    
    # Start crawling
    if st.button("🚀 Start Crawling", type="primary"):
        if not urls:
            st.error("Please enter at least one URL")
            return
        
        if len(urls) > 5:
            st.error("Maximum 5 URLs allowed per request")
            return
        
        # Validate URLs
        valid_urls = []
        for url in urls:
            if url.startswith(('http://', 'https://')):
                valid_urls.append(url)
            else:
                st.warning(f"Invalid URL format: {url}")
        
        if not valid_urls:
            st.error("No valid URLs found")
            return
        
        # Start ingestion
        with st.spinner("Starting ingestion..."):
            response = make_api_request(
                "/ingest",
                method="POST",
                data={"urls": valid_urls}
            )
        
        if "error" not in response:
            if response.get('status') == 'success':
                st.success("✅ Ingestion completed successfully!")
                st.info(f"Chunks created: {response.get('chunks_count', 0)}")
                st.info(f"URLs processed: {response.get('urls_count', 0)}")
            else:
                st.error(f"❌ Ingestion failed: {response.get('message', 'Unknown error')}")
        else:
            st.error(f"❌ Failed to start ingestion: {response.get('error')}")

def show_query_page():
    """Show knowledge query page with chatbot interface."""
    st.header("🤖 Chat with Your Knowledge Base")
    
    # Initialize chat history in session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    # Query input
    query = st.text_input(
        "Ask a question about your knowledge base",
        placeholder="What is machine learning? How does it work?",
        key="query_input"
    )
    
    # Query options
    with st.expander("⚙️ Advanced Options", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            k = st.slider("Number of source documents", 1, 20, 5)
        
        with col2:
            min_similarity = st.slider("Minimum similarity", 0.0, 1.0, 0.3, 0.1)
    
    # Search button
    if st.button("🚀 Ask Question", type="primary"):
        if not query:
            st.error("Please enter a question")
            return
        
        with st.spinner("Thinking... (searching knowledge base and generating answer)"):
            response = make_api_request(
                "/query",
                method="POST",
                data={
                    "query": query,
                    "k": k,
                    "min_similarity": min_similarity
                }
            )
        
        if "error" not in response:
            # Extract response data
            answer = response.get("answer", "No answer generated")
            results = response.get("results", [])
            sources = response.get("sources", [])
            total_results = response.get("total_results", 0)
            
            # Add to chat history
            st.session_state.chat_history.append({
                "question": query,
                "answer": answer,
                "sources": sources,
                "total_results": total_results
            })
            
            # Display the answer prominently
            st.markdown("### 🤖 AI Answer")
            st.markdown(f"**Question:** {query}")
            st.markdown("---")
            
            # Display answer in a nice format
            st.markdown(f"**Answer:**\n\n{answer}")
            
            # Show source information
            if sources:
                st.markdown("### 📚 Sources")
                for i, source in enumerate(sources, 1):
                    with st.expander(f"Source {i}: {source.get('title', 'No title')} (Relevance: {source.get('similarity_score', 0):.3f})"):
                        st.write(f"**URL:** {source.get('url', 'Unknown')}")
                        st.write(f"**Relevance Score:** {source.get('similarity_score', 0):.3f}")
                        st.write(f"**Chunk Index:** {source.get('chunk_index', 0)}")
            
            # Show raw results in expander
            if results:
                with st.expander(f"📄 Raw Document Chunks ({len(results)} found)", expanded=False):
                    for i, result in enumerate(results, 1):
                        st.markdown(f"**Chunk {i}** (Similarity: {result.get('similarity_score', 0):.3f})")
                        st.write(f"**Source:** {result.get('source_url', 'Unknown')}")
                        st.write(f"**Title:** {result.get('title', 'No title')}")
                        st.write(f"**Text:** {result.get('text', 'No text')}")
                        st.markdown("---")
            
            if total_results == 0:
                st.warning("No relevant documents found. Try adjusting your query or similarity threshold.")
        else:
            st.error(f"❌ Query failed: {response.get('error')}")
    
    # Display chat history
    if st.session_state.chat_history:
        st.markdown("### 💬 Chat History")
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
        
        # Display chat history in reverse order (newest first)
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            with st.expander(f"Q: {chat['question'][:50]}{'...' if len(chat['question']) > 50 else ''}", expanded=(i == 0)):
                st.markdown(f"**Question:** {chat['question']}")
                st.markdown(f"**Answer:** {chat['answer']}")
                
                if chat['sources']:
                    st.markdown("**Sources:**")
                    for j, source in enumerate(chat['sources'][:3], 1):  # Show only first 3 sources
                        st.write(f"{j}. {source.get('title', 'No title')} (Relevance: {source.get('similarity_score', 0):.3f})")
                    if len(chat['sources']) > 3:
                        st.write(f"... and {len(chat['sources']) - 3} more sources")

# Task status page removed - no longer needed without Celery

def show_user_stats_page():
    """Show user statistics page."""
    st.header("📊 User Statistics")
    
    # Get user stats
    stats = make_api_request("/stats")
    
    if "error" not in stats:
        # Usage statistics
        st.subheader("📈 Usage Statistics")
        usage = stats.get("usage", {})
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Sites Used", usage.get("sites_used", 0))
            st.metric("Sites Remaining", usage.get("sites_remaining", 0))
            st.metric("Monthly Limit", usage.get("monthly_limit", 5))
        
        with col2:
            st.metric("Can Crawl", "Yes" if usage.get("can_crawl", False) else "No")
            st.metric("TTL Days", usage.get("ttl_days", 0))
        
        # Knowledge base statistics
        st.subheader("🧠 Knowledge Base Statistics")
        kb = stats.get("knowledge_base", {})
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Total Chunks", kb.get("total_chunks", 0))
            st.metric("Index Size (MB)", kb.get("index_size_mb", 0))
        
        with col2:
            st.metric("Has Knowledge Base", "Yes" if kb.get("has_knowledge_base", False) else "No")
            st.metric("Vector Dimension", kb.get("dimension", "N/A"))
        
        # Usage progress bar
        st.subheader("📊 Usage Progress")
        sites_used = usage.get("sites_used", 0)
        monthly_limit = usage.get("monthly_limit", 5)
        progress = sites_used / monthly_limit if monthly_limit > 0 else 0
        
        st.progress(progress)
        st.caption(f"{sites_used}/{monthly_limit} sites used this month")
        
        # Reset button
        if st.button("🔄 Refresh Stats"):
            st.rerun()
    
    else:
        st.error("Failed to load user statistics")

if __name__ == "__main__":
    main()
