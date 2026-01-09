import streamlit as st
import numpy as np  
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model  
import pickle

#load the LSTM model
model = load_model('next_word_lstm.h5')

#load the tokenizer
with open('tokenizer.pickle', 'rb') as handle:  
    tokenizer = pickle.load(handle)

#function to predict the next word
def predict_next_word(model, tokenizer, text, max_sequence_len):    
    sequence = tokenizer.texts_to_sequences([text])[0]
    sequence = pad_sequences([sequence], maxlen=max_sequence_len-1, padding='pre')
    predicted_probs = model.predict(sequence, verbose=0)
    predicted_index = np.argmax(predicted_probs, axis=-1)[0]
    
    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word
    return None

# Streamlit app
st.set_page_config(
    page_title="AI Next Word Studio",
    page_icon="✨",
    layout="centered",
    initial_sidebar_state="collapsed"
)
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

.main {
    background: transparent;
}

.glass-card {
    background: rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-radius: 18px;
    padding: 35px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.25);
    color: white;
}

h1 {
    font-weight: 700;
    letter-spacing: 1px;
}

.subtitle {
    color: #d1d5db;
    font-size: 16px;
    margin-bottom: 25px;
}

.stTextInput input {
    background: rgba(255,255,255,0.15);
    color: white;
    border-radius: 12px;
}

.stButton button {
    background: linear-gradient(90deg, #7f5af0, #2cb67d);
    color: white;
    border-radius: 14px;
    padding: 0.6em 1.4em;
    font-weight: 600;
    border: none;
}

.stButton button:hover {
    transform: scale(1.03);
    transition: 0.2s ease-in-out;
}

.result-box {
    background: rgba(0,0,0,0.35);
    padding: 18px;
    border-radius: 14px;
    margin-top: 25px;
    text-align: center;
    font-size: 20px;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="glass-card">
    <h1>✨ AI Next Word Studio</h1>
    <p class="subtitle">
        An intelligent language model that predicts the next word using deep learning.
    </p>
</div>
""", unsafe_allow_html=True)
input_text = st.text_input(
    "",
    placeholder="Type a phrase... (example: machine learning is)"
)
col1, col2, col3 = st.columns([1,2,1])
with col2:
    predict = st.button("🔮 Predict")

if predict:
    if input_text.strip():
        max_sequence_len = model.input_shape[1] + 1
        next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)

        st.markdown(
            f"""
            <div class="result-box">
                🤖 Predicted Next Word<br><br>
                <b>{next_word}</b>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.warning("⚠️ Please enter a phrase")
st.markdown(
    "<p style='text-align:center; color:#9ca3af; margin-top:40px;'>"
    "Powered by LSTM Neural Networks • Built with Streamlit</p>",
    unsafe_allow_html=True
)
