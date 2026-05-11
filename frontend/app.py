import streamlit as st
import requests
import os

# Configure page
st.set_page_config(page_title="Enterprise RAG Assistant", page_icon="🤖", layout="wide")

# API Base URL - could be configured via env var or secrets in production
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.title("Enterprise RAG Assistant")
st.markdown("A simple, production-structured document assistant using Hybrid Retrieval and Reciprocal Rank Fusion.")

# Sidebar for file upload and settings
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_file = st.file_uploader("Upload PDF, TXT, or DOCX", type=["pdf", "txt", "docx"])
    
    if st.button("Process Document") and uploaded_file:
        with st.spinner("Processing and storing chunks..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                response = requests.post(f"{API_BASE_URL}/upload", files=files)
                
                if response.status_code == 200:
                    data = response.json()
                    st.success(f"Successfully processed! Stored {data['chunks_stored']} chunks.")
                else:
                    st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"Connection error: {e}")
                
    st.divider()
    st.header("Settings")
    debug_mode = st.toggle("Enable Retrieval Debug Mode", value=False)
    
# Main chat interface
st.header("2. Ask Questions")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Display user message
    st.chat_message("user").markdown(prompt)
    
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.spinner("Searching and generating answer..."):
        try:
            response = requests.post(f"{API_BASE_URL}/query", json={"query": prompt})
            
            if response.status_code == 200:
                data = response.json()
                answer = data["answer"]
                citations = data.get("citations", [])
                debug_info = data.get("debug", {})
                
                # Format answer with citations
                full_response = answer
                if citations:
                    full_response += "\n\n**Sources:**\n"
                    for citation in citations:
                        full_response += f"- {citation}\n"
                        
                # Display assistant response
                with st.chat_message("assistant"):
                    st.markdown(full_response)
                    
                # Add to history
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                
                # Debug Mode UI
                if debug_mode:
                    st.divider()
                    st.subheader("🛠️ Retrieval Debug Info")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        with st.expander("Dense Retrieval Top 5"):
                            for i, doc in enumerate(debug_info.get("dense", [])):
                                st.markdown(f"**Rank {i+1}** (Dist: {doc.get('distance', 0):.4f})")
                                st.caption(doc.get("chunk", "")[:200] + "...")
                                
                    with col2:
                        with st.expander("BM25 Retrieval Top 5"):
                            for i, doc in enumerate(debug_info.get("bm25", [])):
                                st.markdown(f"**Rank {i+1}** (Score: {doc.get('score', 0):.4f})")
                                st.caption(doc.get("chunk", "")[:200] + "...")
                                
                    with col3:
                        with st.expander("RRF Fused Top 5"):
                            for i, doc in enumerate(debug_info.get("fused", [])):
                                st.markdown(f"**Rank {i+1}** (RRF: {doc.get('rrf_score', 0):.4f})")
                                st.caption(doc.get("chunk", "")[:200] + "...")
                                
            else:
                st.error(f"API Error: {response.json().get('detail', 'Unknown error')}")
        except Exception as e:
            st.error(f"Connection error: {e}")
