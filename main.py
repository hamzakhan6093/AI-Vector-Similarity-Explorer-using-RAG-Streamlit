import streamlit as st
from dotenv import load_dotenv
import os
from groq import Groq

# Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if groq_api_key is None:
    st.error("GROQ_API_KEY environment variable is not set")
    st.stop()

client = Groq(api_key=groq_api_key)
MODEL = 'llama-3.3-70b-versatile'

# Page configuration
st.set_page_config(
    page_title="AI Vector & Similarity Explorer",
    page_icon="🤖",
    layout="wide",
)

# --- Header ---
st.markdown("""
# 🤖 AI Vector & Similarity Explorer
**Explore word embeddings and semantic similarity using Groq's LLM.**  
This tool allows you to generate high-dimensional vectors for terms and compare the semantic similarity between two terms.
""")

st.markdown("---")

# --- Section: Vector Generation ---
st.subheader("Generate Vector for a Term")
with st.form("vector_form"):
    term = st.text_input("Enter a term:", placeholder="e.g., TechnologyTerm", key="term_input")
    submitted_vector = st.form_submit_button("Generate Vector")
    if submitted_vector:
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": f"Get the vector for '{term}'."}]
            )
            vector = response.choices[0].message.content
            st.success(f"Vector generated successfully for '{term}'!")
            with st.expander("View Vector Output", expanded=True):
                st.text_area("", vector, height=250)
            st.write(f"Vector length: {len(vector)}")
        except Exception as e:
            st.error(f"Error generating vector: {e}")

st.markdown("---")

# --- Section: Similarity Comparison ---
st.subheader("Compare Similarity Between Two Terms")
with st.form("similarity_form"):
    term1 = st.text_input("Term 1:", placeholder="e.g., ConceptA", key="term1_input")
    term2 = st.text_input("Term 2:", placeholder="e.g., ConceptB", key="term2_input")
    submitted_similarity = st.form_submit_button("Compare Similarity")
    if submitted_similarity:
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": f"Compare the similarity between '{term1}' and '{term2}'."}]
            )
            similarity = response.choices[0].message.content
            st.success(f"Similarity comparison completed between '{term1}' and '{term2}'!")
            with st.expander("View Similarity Analysis", expanded=True):
                st.text_area("", similarity, height=300)
        except Exception as e:
            st.error(f"Error comparing similarity: {e}")

st.markdown("---")
st.markdown("""
*💡 Tip: Use concise and meaningful terms to get the best vector and similarity outputs.*
""")
