import warnings
import torch
warnings.filterwarnings("ignore")
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import streamlit as st
import torch
from transformers import pipeline
import pandas as pd

# Set page config must be the first Streamlit command
st.set_page_config(page_title="FinBERT Sentiment Analyzer", page_icon="📈")

# 1. Load the Pre-trained Financial NLP Model
# We use @st.cache_resource so the heavy model only downloads/loads once!
@st.cache_resource
def load_sentiment_model():
    # FinBERT is specifically trained on financial text
    return pipeline("sentiment-analysis", model="ProsusAI/finbert")

# Initialize the analyzer
analyzer = load_sentiment_model()

# 2. Build the Streamlit UI
st.title("📈 Financial Sentiment Analyzer")
st.markdown("""
This Natural Language Processing (NLP) tool uses **FinBERT** (a Transformer model trained on financial communication) to analyze the sentiment of market news, earnings reports, or stock-related social media posts.
""")

# 3. User Input
st.subheader("Enter Market News or Headlines:")
user_input = st.text_area(
    "Paste a headline or paragraph here...", 
    "Apple revenue misses expectations due to supply chain constraints, sending the stock down 4%."
)

if st.button("Analyze Sentiment"):
    if user_input.strip():
        with st.spinner("Processing text through FinBERT..."):
            # 4. Run the NLP Prediction
            result = analyzer(user_input)[0]
            
            # Extract label and confidence score
            label = result['label']
            score = result['score'] * 100
            
            # 5. Display Results with dynamic styling
            st.markdown("### Analysis Result:")
            
            if label == "positive":
                st.success(f"**Bullish (Positive)** 🟢")
            elif label == "negative":
                st.error(f"**Bearish (Negative)** 🔴")
            else:
                st.warning(f"**Neutral** 🟡")
                
            st.write(f"**Model Confidence:** {score:.2f}%")
            
            # Optional: Show the raw text that was analyzed
            with st.expander("View Processed Text"):
                st.write(user_input)
    else:
        st.warning("Please enter some text to analyze.")