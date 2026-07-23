import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import os
import nltk
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics.pairwise import cosine_similarity

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Samskruti College AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS FOR SLEEK MODERN AESTHETICS ---
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Background and containers */
    .stApp {
        background: linear-gradient(135deg, #090a0f 0%, #121320 100%);
        color: #f8fafc;
    }
    
    /* Hide sidebar completely */
    section[data-testid="stSidebar"] {
        display: none !important;
    }
    [data-testid="collapsedControl"] {
        display: none !important;
    }
    
    /* Metrics / Cards Styling */
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        color: #c084fc;
        text-shadow: 0 0 10px rgba(192, 132, 252, 0.3);
    }
    
    .dashboard-card {
        background: rgba(22, 24, 38, 0.6);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        margin-bottom: 15px;
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    
    .dashboard-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.3);
    }
    
    /* Custom Chat Bubbles */
    .user-bubble {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        color: white;
        border-radius: 20px 20px 0px 20px;
        padding: 12px 18px;
        margin: 8px 0;
        max-width: 80%;
        float: right;
        clear: both;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
    }
    
    .bot-bubble {
        background: rgba(22, 24, 38, 0.85);
        color: #f1f5f9;
        border-radius: 20px 20px 20px 0px;
        padding: 12px 18px;
        margin: 8px 0;
        max-width: 80%;
        float: left;
        clear: both;
        border: 1px solid rgba(99, 102, 241, 0.15);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
    }
    
    .message-container {
        width: 100%;
        overflow: hidden;
    }
    
    .metadata-text {
        font-size: 0.8rem;
        color: #a78bfa;
        margin-top: 4px;
        clear: both;
    }
    
    /* Interactive Hover Transitions */
    .stButton>button {
        background: linear-gradient(90deg, #6366f1 0%, #4f46e5 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 28px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.2);
    }
    
    .stButton>button:hover {
        background: linear-gradient(90deg, #818cf8 0%, #6366f1 100%);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4);
        transform: translateY(-2px);
    }
    
    /* Tabs custom styling */
    button[data-baseweb="tab"] {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: #94a3b8 !important;
        background-color: transparent !important;
        border: none !important;
        padding: 12px 24px !important;
        transition: all 0.3s ease !important;
    }
    
    button[aria-selected="true"] {
        color: #c084fc !important;
        border-bottom: 2px solid #8b5cf6 !important;
        text-shadow: 0 0 8px rgba(192, 132, 252, 0.4);
    }

    
    /* Headers decoration */
    .section-header {
        font-size: 1.8rem;
        font-weight: 700;
        border-bottom: 2px solid #8b5cf6;
        padding-bottom: 8px;
        margin-bottom: 20px;
        color: #f1f5f9;
        text-shadow: 0 0 8px rgba(139, 92, 246, 0.2);
    }
    
    .stat-title {
        font-size: 0.9rem;
        color: #a78bfa;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 6px;
        font-weight: 500;
    }
    
    .stat-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f8fafc;
    }
</style>
""", unsafe_allow_html=True)

# --- CACHED MODEL LOADING ---
@st.cache_resource
def load_nlp_resources():
    # Ensure NLTK data is downloaded
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    
    # Check if files exist
    files = ['faq_model.joblib', 'tfidf_vectorizer.joblib', 'label_encoder.joblib', 'faq_dataset.joblib']
    for file in files:
        if not os.path.exists(file):
            return None, None, None, None, None
            
    clf = joblib.load('faq_model.joblib')
    vectorizer = joblib.load('tfidf_vectorizer.joblib')
    label_enc = joblib.load('label_encoder.joblib')
    df = joblib.load('faq_dataset.joblib')
    
    # Pre-generate TF-IDF matrix for similarity searching
    matrix = vectorizer.transform(df['processed_question'])
    return clf, vectorizer, label_enc, df, matrix

clf_model, tfidf_vectorizer, label_encoder, df_dataset, tfidf_matrix = load_nlp_resources()

# Initialize Lemmatizer and Stopwords list
lemmatizer = nltk.stem.WordNetLemmatizer()
stop_words = set(nltk.corpus.stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    words = nltk.word_tokenize(text)
    cleaned_words = [
        lemmatizer.lemmatize(word) 
        for word in words 
        if word not in stop_words
    ]
    return " ".join(cleaned_words)

# --- BOT RESPONSE PIPELINE ---
def get_bot_response(user_query):
    if not df_dataset is not None:
        return {
            "answer": "Error: Models are not trained. Please run the Jupyter notebook or train.py script first.",
            "category": "Error",
            "confidence": 0.0,
            "similar_questions": []
        }
        
    processed_query = preprocess_text(user_query)
    if not processed_query.strip():
        return {
            "answer": "I am the Samskruti College Support Assistant. How can I help you today? Please ask about Admissions, Course Fees, Hostels, or Placements.",
            "category": "General",
            "confidence": 100.0,
            "similar_questions": []
        }
        
    query_vector = tfidf_vectorizer.transform([processed_query])
    
    # Predict Category
    category_probs = clf_model.predict_proba(query_vector)[0]
    predicted_cat_idx = np.argmax(category_probs)
    predicted_category = label_encoder.inverse_transform([predicted_cat_idx])[0]
    category_confidence = category_probs[predicted_cat_idx]
    
    # Calculate Cosine Similarity
    similarity_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    best_idx = np.argmax(similarity_scores)
    best_score = similarity_scores[best_idx]
    
    # Hybrid Confidence Metrics
    hybrid_confidence = (category_confidence * 0.4) + (best_score * 0.6)
    
    # Threshold check
    if best_score < 0.20:
        return {
            "answer": "I'm sorry, I couldn't find a sufficiently matching question in our database. You can try checking our Contact details in the sidebar to speak to an administrator, or rephrase your question (e.g. 'What is the hostel fee?').",
            "category": "N/A",
            "confidence": float(hybrid_confidence * 100),
            "similar_questions": []
        }
        
    # Get top 3 similar questions
    top_indices = np.argsort(similarity_scores)[::-1][:3]
    similar_qs = []
    for idx in top_indices[1:]:
        if similarity_scores[idx] > 0.15:
            similar_qs.append({
                "question": df_dataset.iloc[idx]['question'],
                "similarity": float(similarity_scores[idx] * 100)
            })
            
    return {
        "answer": df_dataset.iloc[best_idx]['answer'],
        "matched_question": df_dataset.iloc[best_idx]['question'],
        "category": df_dataset.iloc[best_idx]['category'],
        "confidence": float(hybrid_confidence * 100),
        "similarity_score": float(best_score * 100),
        "similar_questions": similar_qs
    }

# --- VOICE TRANSCRIPTION & SYNTHESIS HANDLERS ---
# Helper to read text aloud in the user's browser using SpeechSynthesis
def text_to_speech(text):
    if text:
        clean_text = text.replace('"', '\\"').replace('\n', ' ')
        tts_html = f"""
        <script>
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel(); // Stop any ongoing speech
            const utter = new SpeechSynthesisUtterance("{clean_text}");
            utter.lang = 'en-IN'; // Indian-English Accent
            utter.rate = 1.0;
            window.speechSynthesis.speak(utter);
        }}
        </script>
        """
        st.components.v1.html(tts_html, height=0, width=0)

# --- APPLICATION HEADER ---
st.markdown("""
    <div style="display: flex; align-items: center; justify-content: space-between; border-bottom: 2px solid rgba(99, 102, 241, 0.25); padding-bottom: 15px; margin-bottom: 30px;">
        <div style="display: flex; align-items: center;">
            <div style="font-size: 3.2rem; margin-right: 18px; filter: drop-shadow(0 0 8px rgba(139, 92, 246, 0.4));">🎓</div>
            <div>
                <h1 style="margin: 0; font-size: 2.3rem; font-weight: 700; color: #f8fafc; background: linear-gradient(to right, #a78bfa, #f472b6, #60a5fa); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Samskruti College of Engineering and Technology</h1>
                <p style="margin: 5px 0 0 0; color: #a78bfa; font-size: 1.1rem; font-weight: 400; letter-spacing: 0.5px;">AI-Powered College Information & Support Assistant</p>
            </div>
        </div>
        <div style="text-align: right;">
            <span style="background: rgba(139, 92, 246, 0.15); color: #c084fc; border: 1px solid rgba(139, 92, 246, 0.3); padding: 8px 16px; border-radius: 24px; font-weight: 600; font-size: 0.9rem; box-shadow: 0 2px 10px rgba(139, 92, 246, 0.1);">
                Academic Year 2026-27
            </span>
        </div>
    </div>
""", unsafe_allow_html=True)

# --- SESSION STATE INITIALIZATION ---
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'last_query' not in st.session_state:
    st.session_state.last_query = ""
if 'tts_queue' not in st.session_state:
    st.session_state.tts_queue = None

# Checking if models loaded correctly
if df_dataset is None:
    st.error("⚠️ Model files (`*.joblib`) not found! Please run the training script to generate the models.")
    if st.button("🚀 Run Model Training Now"):
        with st.spinner("Training NLP Models..."):
            os.system("python train.py")
            st.rerun()
    st.stop()

# --- MAIN APP LAYOUT (TABS) ---
tab_chat, tab_dashboard = st.tabs([
    "💬 AI Chat Assistant", 
    "📊 College Insights Dashboard"
])

# --- TAB 1: AI CHAT ASSISTANT ---
with tab_chat:
    st.markdown("<div class='section-header'>💬 Interactive AI Assistant</div>", unsafe_allow_html=True)
    st.markdown("Ask any question about our college (e.g., *'What is the CSE intake?'*, *'How are the placement packages?'*, *'What are the library timings?'*).")
    
    col_chat_main, col_chat_side = st.columns([7, 3])
    
    with col_chat_side:
        # Settings & Quick Explorer on the right
        st.markdown("<div style='background: rgba(22, 24, 38, 0.6); padding: 18px; border-radius: 12px; border: 1px solid rgba(99, 102, 241, 0.15); margin-bottom: 20px;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#a78bfa; margin-top: 0; font-weight:600; font-size: 1.1rem;'>🎙️ Voice & Controls</h4>", unsafe_allow_html=True)
        enable_tts = st.checkbox("Text-to-Speech (Speak Answers)", value=True, help="Read chatbot answers aloud in the browser")
        
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.last_query = ""
            st.success("Chat history cleared!")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Category Explorer
        st.markdown("<div style='background: rgba(22, 24, 38, 0.6); padding: 18px; border-radius: 12px; border: 1px solid rgba(99, 102, 241, 0.15); margin-bottom: 20px;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#a78bfa; margin-top: 0; font-weight:600; font-size: 1.1rem;'>📂 Category Explorer</h4>", unsafe_allow_html=True)
        categories = sorted(df_dataset['category'].unique())
        selected_sidebar_cat = st.selectbox("Select Category to view FAQs", ["All Categories"] + categories)
        
        filtered_sidebar_df = df_dataset
        if selected_sidebar_cat != "All Categories":
            filtered_sidebar_df = df_dataset[df_dataset['category'] == selected_sidebar_cat]
            
        sample_faqs = filtered_sidebar_df.sample(min(5, len(filtered_sidebar_df)), random_state=42)
        for index, row in sample_faqs.iterrows():
            with st.expander(f"📌 {row['question'][:30]}..."):
                st.markdown(f"**Q:** {row['question']}\n\n**A:** {row['answer']}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Helpline Info
        st.markdown("<div style='background: rgba(22, 24, 38, 0.6); padding: 18px; border-radius: 12px; border: 1px solid rgba(99, 102, 241, 0.15);'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#a78bfa; margin-top: 0; font-weight:600; font-size: 1.1rem;'>📞 Contact Helpline</h4>", unsafe_allow_html=True)
        st.markdown("""
            📱 **Admissions:** +91-9701368996  
            📧 **Email:** info@samskruti.ac.in  
            📍 **Location:** Ghatkesar, Hyderabad
        """)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_chat_main:
        # Chat display container
        chat_container = st.container()
        
        with chat_container:
            # Initial greeting if chat history is empty
            if not st.session_state.chat_history:
                st.markdown("""
                <div class='message-container'>
                    <div class='bot-bubble'>
                        👋 Hello! I am the Samskruti College Support Assistant. 
                        I can answer questions regarding B.Tech admissions, courses, fee structures, library facilities, hostel rules, exam procedures, and placements. 
                        How can I assist you today?
                    </div>
                    <div class='metadata-text'>System Assistant • 9:30 AM</div>
                </div>
                """, unsafe_allow_html=True)
                
            for chat in st.session_state.chat_history:
                if chat['sender'] == 'user':
                    st.markdown(f"""
                    <div class='message-container'>
                        <div class='user-bubble'>{chat['message']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='message-container'>
                        <div class='bot-bubble'>
                            {chat['message']}
                            <div style="margin-top: 10px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.1); font-size: 0.75rem; color:#94a3b8; display:flex; justify-content:space-between;">
                                <span>🏷️ Category: <b>{chat['category']}</b></span>
                                <span>🎯 Confidence: <b>{chat['confidence']:.1f}%</b></span>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Show similar recommendations if any
                    if chat.get('similar_questions'):
                        with st.expander("💡 You might also want to ask:"):
                            for sq in chat['similar_questions']:
                                st.write(f"- {sq['question']} (similarity: {sq['similarity']:.1f}%)")

        # Speak aloud trigger if queue is populated
        if st.session_state.tts_queue and enable_tts:
            text_to_speech(st.session_state.tts_queue)
            st.session_state.tts_queue = None

    # Chat Input Box
    user_query = st.chat_input("Type your question here...")
    
    if user_query:
        # Append User Message
        st.session_state.chat_history.append({'sender': 'user', 'message': user_query})
        
        # Get Response
        with st.spinner("Analyzing query and searching database..."):
            response = get_bot_response(user_query)
            
        # Append Bot Message
        st.session_state.chat_history.append({
            'sender': 'bot',
            'message': response['answer'],
            'category': response['category'],
            'confidence': response['confidence'],
            'similar_questions': response.get('similar_questions', [])
        })
        
        # Set TTS Queue
        st.session_state.tts_queue = response['answer']
        
        # Rerun to refresh history UI
        st.rerun()

# --- TAB 2: COLLEGE INSIGHTS DASHBOARD ---
with tab_dashboard:
    st.markdown("<div class='section-header'>📊 College Analytics & FAQ Distribution</div>", unsafe_allow_html=True)
    
    # 4 Cards/Stats on top
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class='dashboard-card'>
            <div class='stat-title'>Total FAQ Records</div>
            <div class='stat-val'>385</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='dashboard-card'>
            <div class='stat-title'>Placement Rate</div>
            <div class='stat-val'>84.2%</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='dashboard-card'>
            <div class='stat-title'>NBA Accredited</div>
            <div class='stat-val'>CSE, ECE, EEE</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class='dashboard-card' style='border: 1px solid #4f46e5;'>
            <div class='stat-title'>Affiliation</div>
            <div class='stat-val'>JNTUH (A+)</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("### 📈 Visual Analytics")
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        # Category distribution Pie Chart
        category_counts = df_dataset['category'].value_counts().reset_index()
        category_counts.columns = ['Category', 'Count']
        
        fig_pie = px.pie(
            category_counts, 
            values='Count', 
            names='Category', 
            title='FAQ Category Distribution',
            color_discrete_sequence=['#8b5cf6', '#a78bfa', '#ec4899', '#f472b6', '#60a5fa'],
            template="plotly_dark"
        )
        fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col_chart2:
        # Analytics on "most visited topics" - mock data based on realistic searches
        mock_topic_visits = pd.DataFrame({
            'Topic': ['Hostel Fee & Wifi', 'CSE Admissions & Intake', 'Placement Salaries', 'Scholarship ePASS', 'Midterm Exams Rules', 'Contact Details', 'Bus Transport', 'Srujana Cultural Fest'],
            'Queries Logged': [142, 118, 98, 85, 76, 68, 59, 44]
        })
        
        fig_bar = px.bar(
            mock_topic_visits,
            x='Queries Logged',
            y='Topic',
            orientation='h',
            title='Top Searched Student Queries',
            color='Queries Logged',
            color_continuous_scale=['#4f46e5', '#8b5cf6', '#ec4899'],
            template="plotly_dark"
        )
        fig_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_bar, use_container_width=True)