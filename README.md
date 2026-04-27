# 📈 Financial Sentiment Analyzer: NLP with FinBERT

## Overview
This project is a production-ready Natural Language Processing (NLP) application that analyzes the market sentiment of financial news, earnings reports, and stock-related headlines. By leveraging a specialized Large Language Model (LLM), it instantly classifies financial text as **Bullish (Positive)**, **Bearish (Negative)**, or **Neutral**, providing quantifiable metrics for algorithmic trading or market research.

## Tech Stack
* **Language:** Python
* **NLP Framework:** Hugging Face (`transformers`)
* **Deep Learning Engine:** PyTorch
* **Pre-Trained Model:** FinBERT (`ProsusAI/finbert`)
* **Deployment:** Streamlit

## Methodology
### 1. Model Selection & Implementation
* Integrated **FinBERT**, a BERT-based language model specifically fine-tuned on a massive corpus of financial communication (Financial PhraseBank and corporate reports).
* Utilized the Hugging Face `pipeline` architecture to handle tokenization, inference, and label decoding efficiently.

### 2. Application Architecture
* Developed an interactive front-end using **Streamlit** to allow users to input raw market headlines.
* Implemented caching mechanisms (`@st.cache_resource`) to load the heavy 400MB PyTorch model directly into memory once, ensuring near-instantaneous inference times for subsequent queries.
* Built dynamic routing to parse the model's output tensors into human-readable business insights (Positive, Negative, Neutral) along with probabilistic confidence scores.

## Local Execution
To run this NLP application locally:
1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install transformers torch pandas streamlit
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```
