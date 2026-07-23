# 🎓 AI-Powered College Information and Support Assistant

A complete, end-to-end Final Year Academic Project built with Python, Natural Language Processing (NLP), Machine Learning, and Streamlit. This system provides a 24/7 intelligent assistant helping students, parents, and visitors get answers to FAQs regarding admissions, courses, departments, fee structure, placements, hostel facilities, and more for **Samskruti College of Engineering and Technology**.

---

## 📂 Project Directory Structure

```text
college_assistant_project/
│
├── dataset.csv            # FAQ dataset (385 realistic records)
├── notebook.ipynb         # Complete NLP research workflow (EDA, pre-processing, TF-IDF, Cosine Similarity, classification)
├── app.py                 # Streamlit interactive application (Premium Chatbot, Voice, and Dashboard)
├── app_lite.py            # Streamlit simplified version (Pure Streamlit widgets, no HTML/CSS, easy to read)
├── question.txt           # List of 40 sample questions to copy-paste and test
├── requirements.txt       # List of Python library dependencies
├── README.md              # Project documentation and submission guide
│
├── faq_model.joblib       # Serialized Logistic Regression category classifier
├── tfidf_vectorizer.joblib# Serialized TF-IDF feature extractor
├── label_encoder.joblib   # Serialized LabelEncoder for category mapping
└── faq_dataset.joblib     # Serialized processed Pandas DataFrame
```

---

## ⚡ Key Features

1. **Intelligent Chatbot Interface:**
   - Real-time question answering with a ChatGPT-style conversational feed.
   - Dual-engine NLP search: combines **Logistic Regression** (classification) and **Cosine Similarity** (semantic matching).
   - Dynamic indicators displaying the predicted category and **hybrid confidence score (%)**.
   - Recommends alternative similar questions based on cosine proximity.

2. **Web-Based Voice Assistance:**
   - **Speech-to-Text (STT):** Speak questions directly using the browser's built-in Web Speech API panel (Chrome/Edge compatible) without requiring heavy local system configurations.
   - **Text-to-Speech (TTS):** Chatbot responses are automatically read aloud back to the user with a realistic regional accent.

3. **Analytics Dashboard:**
   - Visualizes FAQ category distributions using **Plotly Pie Charts**.
   - Highlights student search trends and mock analytics using **Plotly Bar Charts**.
   - High-level KPIs showing total records, placement rate, accredited branches, and JNTUH affiliation parameters.

4. **Educational Viva Prep Portal:**
   - Detailed visual workflow diagram (Mermaid flow).
   - In-depth, beginner-friendly explanations of NLP preprocessing, mathematical formulas for TF-IDF and Cosine Similarity, and classification models.

---

## 🛠️ Installation & Setup Guide

Ensure Python 3.8+ is installed on your Windows system. Follow the steps below:

### 1. Clone or Copy Project Files
Navigate to the directory where you want to place the project. For example:
```bash
cd "D:\Samskruti College of Engineering\College Information and Support Assistant"
```

### 2. Install Required Dependencies
Install the required packages listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

*Note: All dependencies are standard PyPI distributions including Pandas, Scikit-Learn, NLTK, Streamlit, and Plotly.*

---

## 🚀 Execution Guide

### Run Model Training / Setup
All `.joblib` files are already pre-trained and saved in your folder. If you ever want to re-train the models or explore the step-by-step pipeline:
1. Open the directory in VS Code or run a Jupyter server.
2. Open `notebook.ipynb`.
3. Select "Run All" to execute all code blocks. This will regenerate the `.joblib` binaries dynamically.

### Start the Streamlit Web Application
You can run either the **Premium UI** version or the **Simplified (Lite)** version:

* **To run the Premium Version (featuring glassmorphism UI, voice STT/TTS, and Plotly dashboards):**
  ```bash
  streamlit run app.py
  ```
  
* **To run the Simplified Version (pure Streamlit elements, lightweight code, easy to explain):**
  ```bash
  streamlit run app_lite.py
  ```

The application will automatically launch in your default web browser at `http://localhost:8501`.

---

## 🧠 AI/NLP Technical Architecture

The assistant employs a robust, hybrid machine learning approach:

1. **Text Preprocessing:**
   - Custom regex cleans input text of punctuation and special symbols.
   - NLTK converts text to tokens, removes stopwords (e.g. "and", "the"), and lemmatizes words to their root forms (e.g., "fees" -> "fee").
2. **Vectorization (TF-IDF):**
   - Calculates Term Frequency (TF) and Inverse Document Frequency (IDF) weights to project the textual query into a high-dimensional feature space.
3. **Category Prediction (Logistic Regression):**
   - The TF-IDF vector is passed into a trained Logistic Regression model. This classifies the category of the question (e.g., *Academics*, *Scholarships*, *Hostel*) and yields a class probability distribution.
4. **Sentence Matching (Cosine Similarity):**
   - The query vector is compared against all pre-calculated TF-IDF vectors in the FAQ database using cosine similarity. The FAQ with the highest similarity score is retrieved.
5. **Confidence Score Fusion:**
   - The final confidence score combines the category classification probability ($40\%$) and the semantic cosine similarity ($60\%$) to produce a highly accurate confidence percentage. If the cosine similarity score is below $20\%$, a helpful fallback response is triggered.

---

## 📊 FAQ Categories Covered

- **Admissions:** Criteria, eligibility, Counseling codes (TS EAMCET / TS ICET code: **SMEC**), Category B management quota.
- **Academics:** Attendance rules, credits, midterm scoring, mentoring.
- **Departments:** CSE, CSE (AI & ML), IT, ECE, EEE, Mechanical, Civil (intake, HODs, laboratories).
- **Placements:** Training (CRT), average package, top hiring companies, internships.
- **Scholarships:** TS ePASS fee reimbursement (RTF & MTF), NSP schemes, merit waivers.
- **Hostel:** Boarding fees, mess menus, timing restrictions, facilities, Wi-Fi.
- **Library:** Timings, borrowing terms, digital catalog, reference material.
- **Examination:** Passing marks, revaluation process, supplementary exams, CGPA.
- **Events:** Srujana Cultural Fest, technical fests, student clubs, hackathons.
- **Contact:** Campus layout, bus transport routes, anti-ragging numbers, principal contacts.

---

## 🎓 Academic Viva Cheat-Sheet

Here are typical questions external examiners ask during the final year project defense (viva):

* **Q: Why combine Cosine Similarity and Logistic Regression?**
  * **A:** Cosine similarity finds the closest wording matches, while Logistic Regression confirms the question's overall intent/category. Combining them prevents the chatbot from matching words out of context (e.g., matching the word "fee" in hostel vs. admission categories).
* **Q: What is Lemmatization and how is it different from Stemming?**
  * **A:** Stemming cuts off suffixes blindly (e.g., "studying" becomes "studi"), whereas Lemmatization uses a dictionary (WordNet) to return the actual, linguistically correct base word (e.g., "studies" becomes "study").
* **Q: Why use TF-IDF instead of simple word counts?**
  * **A:** TF-IDF penalizes common words (like "what", "is", "college") and gives higher weight to rare, meaningful keywords (like "placements", "scholarship"), leading to superior search matching.
* **Q: Why does the voice assistant run client-side (via Web Speech API)?**
  * **A:** Traditional Python speech tools like `pyttsx3` or `SpeechRecognition` run on the server side. They cannot access the user's browser microphone or speaker in a web deployment. Using HTML5's Web Speech API allows the voice processing to occur entirely in the user's browser, ensuring seamless operations.
