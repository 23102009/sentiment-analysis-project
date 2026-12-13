
import streamlit as st
import joblib

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis AI",
    page_icon="💜",
    layout="centered"
)

# Load AI model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Session state
if "review_text" not in st.session_state:
    st.session_state.review_text = ""

# Sample review function
def load_sample():
    st.session_state.review_text = st.session_state.sample_choice

# Clear function
def clear_text():
    st.session_state.review_text = ""

# Custom design
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101426, #211b3b);
    color: white;
}

.main .block-container {
    max-width: 850px;
    padding-top: 2rem;
}

h1 {
    color: white;
    text-align: center;
    font-size: 42px !important;
}

.subtitle {
    text-align: center;
    color: #c4bddc;
    font-size: 17px;
    margin-bottom: 30px;
}

.info-card, .result-card {
    background: #292442;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #514477;
    margin-bottom: 20px;
}

.stTextArea textarea {
    background-color: #292442 !important;
    color: white !important;
    border: 1px solid #7664a8 !important;
    border-radius: 12px !important;
}

.stButton button {
    background: linear-gradient(90deg, #7952d9, #a16be8);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 45px;
    font-weight: bold;
}

.stButton button:hover {
    border: 1px solid white;
    color: white;
}

.footer {
    text-align: center;
    color: #aaa0c5;
    margin-top: 40px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# Application heading
st.markdown(
    "<h1>💜 Sentiment Analysis AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Discover the emotion behind your words using Artificial Intelligence</p>',
    unsafe_allow_html=True
)

# Introduction
st.markdown("""
<div class="info-card">
<h3>📝 Analyse Your Text</h3>
<p>Enter a sentence or review and let AI analyse its sentiment.</p>
</div>
""", unsafe_allow_html=True)

# Sample reviews
st.markdown("### 💡 Try a Sample Review")

st.selectbox(
    "Choose a sample sentence:",
    [
        "I love this product. It is amazing!",
        "The service was excellent and I am very happy.",
        "This is the worst experience I have ever had.",
        "I am disappointed with the poor quality."
    ],
    key="sample_choice"
)

col1, col2 = st.columns(2)

with col1:
    st.button(
        "Use Sample",
        on_click=load_sample,
        use_container_width=True
    )

with col2:
    st.button(
        "Clear Text",
        on_click=clear_text,
        use_container_width=True
    )

# Text input
user_text = st.text_area(
    "Enter your text:",
    key="review_text",
    height=150,
    placeholder="Write your review here..."
)

# Analyse sentiment
if st.button("✨ Analyse Sentiment", use_container_width=True):

    if not user_text.strip():
        st.warning("Please enter some text first.")

    else:
        text_features = vectorizer.transform([user_text])
        prediction = model.predict(text_features)[0]

        result = str(prediction).strip()
        sentiment = result.lower()

        st.markdown("### 📊 Analysis Result")

        if "positive" in sentiment:
            st.success("😊 POSITIVE SENTIMENT")

        elif "negative" in sentiment:
            st.error("☹️ NEGATIVE SENTIMENT")

        else:
            st.info(f"Predicted Sentiment: {result}")

        st.caption(f"Model prediction: {result}")

# About project
with st.expander("ℹ️ About This Project"):

    st.write("""
    **Sentiment Analysis AI** is a machine learning application
    that analyses text and predicts its sentiment.

    **Technologies Used:**
    - Python
    - Streamlit
    - Scikit-learn
    - TF-IDF Vectorizer
    - Machine Learning

    **How does it work?**

    1. The user enters a sentence.
    2. TF-IDF converts the text into numerical features.
    3. The trained machine learning model analyses the features.
    4. The application displays the predicted sentiment.
    """)

# Footer
st.markdown(
    '<div class="footer">Powered by Python & Machine Learning | Sentiment Analysis Project</div>',
    unsafe_allow_html=True
)
