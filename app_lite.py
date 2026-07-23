import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import nltk
from sklearn.metrics.pairwise import cosine_similarity

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI Powered College Information and Support System",
    page_icon="🎓",
    layout="centered"
)

# --- TITLE ---
st.title("🎓 AI Powered College Information and Support System")
st.write(
    "This chatbot answers questions about admissions, fees, hostel facilities, library services, placements, and other college information."
)

# --- DOWNLOAD NLTK RESOURCES ---
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# --- LOAD TRAINED MODELS ---
try:
    clf_model = joblib.load('faq_model.joblib')
    tfidf_vectorizer = joblib.load('tfidf_vectorizer.joblib')
    label_encoder = joblib.load('label_encoder.joblib')
    df_dataset = joblib.load('faq_dataset.joblib')

    tfidf_matrix = tfidf_vectorizer.transform(
        df_dataset['processed_question']
    )

except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

# --- TEXT CLEANING ---
lemmatizer = nltk.stem.WordNetLemmatizer()
stop_words = set(nltk.corpus.stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    words = nltk.word_tokenize(text)

    cleaned_words = []
    for word in words:
        if word not in stop_words:
            cleaned_words.append(
                lemmatizer.lemmatize(word)
            )

    return " ".join(cleaned_words)

# --- CHATBOT ENGINE ---
def find_best_answer(user_question):

    cleaned_query = clean_text(user_question)

    if cleaned_query == "":
        return "Please type a valid question!", "General", 100.0

    query_vector = tfidf_vectorizer.transform([cleaned_query])

    category_index = clf_model.predict(query_vector)
    category_name = label_encoder.inverse_transform(category_index)[0]

    similarities = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    best_match_idx = np.argmax(similarities)
    best_score = similarities[best_match_idx]

    if best_score < 0.20:
        return (
            "I'm sorry, I don't have the answer to that specific question. Please try asking another question.",
            "N/A",
            0.0
        )

    answer = df_dataset.iloc[best_match_idx]['answer']
    confidence_percentage = best_score * 100

    return answer, category_name, confidence_percentage

# --- CHAT HISTORY ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# --- USER INPUT ---
user_question = st.chat_input(
    "Ask a question about admissions, fees, hostel, library, placements..."
)

if user_question:

    # Display user message
    st.session_state.messages.append(
        {"role": "user", "content": user_question}
    )

    with st.chat_message("user"):
        st.write(user_question)

    # Generate answer
    with st.spinner("Searching for the best answer..."):
        answer, category, confidence = find_best_answer(user_question)

    assistant_response = f"""
{answer}

📁 Category: **{category}**

🎯 Confidence: **{confidence:.1f}%**
"""

    # Display assistant response
    with st.chat_message("assistant"):
        st.write(assistant_response)

    st.session_state.messages.append(
        {"role": "assistant", "content": assistant_response}
    )