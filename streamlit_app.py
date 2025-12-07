import streamlit as st
import pickle
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import time

# ==========================================
# 1. PAGE CONFIGURATION & CSS STYLING
# ==========================================
st.set_page_config(
    page_title="News Headline Generator",
    page_icon="📰",
    layout="centered"
)

# Custom CSS for a clean, modern, and readable UI
st.markdown("""
    <style>
    /* FORCE LIGHT MODE TEXT COLORS & FONTS */
    html, body, [class*="css"] {
        font-family: 'Segoe UI', Helvetica, sans-serif;
    }
    
    /* Main Background - Soft Gradient */
    .stApp {
        background: linear-gradient(180deg, #F0F2F6 0%, #FFFFFF 100%);
    }
    
    /* Headings - Force Dark Colors */
    h1, h2, h3 {
        color: #0E1117 !important;
        font-weight: 700 !important;
    }
    
    h1 {
        text-align: center;
        padding-bottom: 10px;
        font-size: 3rem !important;
    }
    
    /* Paragraphs & Labels - Force Dark Grey */
    p, label, .stMarkdown {
        color: #262730 !important;
        font-size: 1.1rem;
    }
    
    /* Input Text Area Styling */
    .stTextArea textarea {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 2px solid #E0E0E0;
        border-radius: 10px;
    }
    .stTextArea textarea:focus {
        border-color: #FF4B4B;
        box-shadow: 0 0 5px rgba(255, 75, 75, 0.2);
    }

    /* Classification Result Box (Green) */
    .cls-box {
        background-color: #E8F5E9; 
        border: 2px solid #4CAF50;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    .cls-title {
        color: #1B5E20 !important;
        font-size: 2rem;
        font-weight: bold;
        margin: 10px 0;
    }
    
    /* Generation Result Box (Purple) */
    .gen-box {
        background-color: #F3E5F5; 
        border: 2px solid #9C27B0;
        border-radius: 10px;
        padding: 20px;
        margin-top: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    .gen-title {
        color: #4A148C !important;
        font-size: 1.5rem;
        font-weight: bold;
        font-style: italic;
    }
    
    /* Button Styling */
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        height: 50px;
        font-size: 18px;
        font-weight: 600;
        background-color: #FF4B4B;
        color: white !important;
        border: none;
        transition: background-color 0.3s ease;
    }
    .stButton > button:hover {
        background-color: #D32F2F;
        color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. MODEL LOADING
# ==========================================

# Map generic number predictions to actual BBC categories
# 0=Business, 1=Entertainment, 2=Politics, 3=Sport, 4=Tech
CATEGORY_MAP = {
    0: "BUSINESS",
    1: "ENTERTAINMENT",
    2: "POLITICS",
    3: "SPORTS",
    4: "TECH"
}

@st.cache_resource
def load_classifier():
    """Loads the Scikit-Learn Classification Model"""
    try:
        with open('best_classification_model.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        return None

@st.cache_resource
def load_generator():
    """Loads the T5 Fine-Tuned Headline Generator"""
    try:
        # 1. Try loading local fine-tuned model
        model_path = "./best_seq2seq_model"
        tokenizer = T5Tokenizer.from_pretrained(model_path)
        model = T5ForConditionalGeneration.from_pretrained(model_path)
    except:
        # 2. Fallback to base model if local files missing (Safety net)
        st.warning("⚠️ Local fine-tuned model not found. Using default T5-small.")
        model_path = "t5-small"
        tokenizer = T5Tokenizer.from_pretrained(model_path)
        model = T5ForConditionalGeneration.from_pretrained(model_path)
        
    device = "cpu" # Streamlit Cloud uses CPU
    model.to(device)
    return tokenizer, model, device

# Initialize Models
classifier = load_classifier()
tokenizer, gen_model, device = load_generator()

# ==========================================
# 3. UI LAYOUT
# ==========================================

st.markdown("<h1>📰 News Headline Generator</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Automated News Classification & Headline Generation</p>", unsafe_allow_html=True)
st.write("") # Spacer

# Create Tabs
tab1, tab2 = st.tabs(["🏷️ **CLASSIFY NEWS**", "✍️ **GENERATE HEADLINE**"])

# --- TAB 1: CLASSIFICATION ---
with tab1:
    st.write("")
    st.markdown("### Paste News Article")
    st.markdown("Identify if the news is Sport, Business, Tech, Politics, or Entertainment.")
    
    user_input_cls = st.text_area("Content to classify:", height=200, label_visibility="collapsed", key="cls_input", placeholder="Paste article text here...")
    
    if st.button("Detect Category"):
        if user_input_cls:
            if classifier:
                with st.spinner('Analyzing patterns...'):
                    time.sleep(0.5) # UI Smoothness
                    
                    # Predict
                    prediction_idx = classifier.predict([user_input_cls])[0]
                    
                    # Convert Number (0-4) to Name (Business, etc.)
                    label = CATEGORY_MAP.get(int(prediction_idx), "UNKNOWN")
                    
                    # Display Result
                    st.markdown(f"""
                        <div class="cls-box">
                            <p style="color:#2E7D32 !important; font-weight:bold; margin-bottom:0;">PREDICTED CATEGORY</p>
                            <div class="cls-title">{label}</div>
                        </div>
                    """, unsafe_allow_html=True)
            else:
                st.error("❌ Classifier model file (best_classification_model.pkl) not found.")
        else:
            st.warning("⚠️ Please enter some text first.")

# --- TAB 2: HEADLINE GENERATION ---
with tab2:
    st.write("")
    st.markdown("### Paste News Article")
    st.markdown("The AI will read the article and write a short, punchy headline.")
    
    user_input_gen = st.text_area("Content to summarize:", height=200, label_visibility="collapsed", key="gen_input", placeholder="Paste article text here...")
    
    if st.button("Generate Headline"):
        if user_input_gen:
            with st.spinner('Reading article & writing headline...'):
                try:
                    # Preprocess inputs
                    # Note: We use "headline: " prefix because that's how we retrained it
                    input_text = "headline: " + user_input_gen 
                    
                    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).to(device)
                    
                    # Generate Headline
                    outputs = gen_model.generate(
                        inputs.input_ids, 
                        max_length=35,       # Cap length for headlines
                        min_length=5,        # Minimum length
                        length_penalty=1.5,  # Encourages brevity
                        num_beams=4,         # Beam search for quality
                        early_stopping=True
                    )
                    
                    headline = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    
                    # Display Result
                    st.markdown(f"""
                        <div class="gen-box">
                            <p style="color:#6A1B9A !important; font-weight:bold; margin-bottom:5px;">AI GENERATED HEADLINE</p>
                            <div class="gen-title">"{headline}"</div>
                        </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Error during generation: {e}")
        else:
            st.warning("⚠️ Please enter some text first.")

# Footer
st.markdown("---")
st.markdown("<div style='text-align: center; color: #888; font-size: 0.8em;'>Built with Streamlit • Transformers • Scikit-Learn</div>", unsafe_allow_html=True)