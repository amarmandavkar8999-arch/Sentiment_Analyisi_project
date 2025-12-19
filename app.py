import streamlit as st
from transformers import pipeline

# 1. Page Configuration (Title & Icon in Browser Tab)
st.set_page_config(page_title="Sentiment Pro", page_icon="🎭", layout="centered")

# 2. Custom CSS for a "Card" look and better styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stTextArea textarea {
        border-radius: 10px;
    }
    .sentiment-card {
        padding: 20px;
        border-radius: 15px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Cache the Model
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

with st.spinner("Initializing AI Model..."):
    analyzer = load_model()

# 4. App Header
st.title("🎭 Sentiment Analysis Pro")
st.markdown("Discover the emotional tone of your text in seconds.")
st.divider()

# 5. User Input Section
text = st.text_area("Enter your text below:", placeholder="e.g., I absolutely love the design of this product!", height=150)

# 6. Analysis Logic
if st.button("Analyze Now", type="primary", use_container_width=True):
    if text:
        with st.spinner("Analyzing..."):
            result = analyzer(text)[0]
            label = result['label']
            score = result['score']
            
            # 7. Attractive Results Display
            st.markdown('<div class="sentiment-card">', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Use emojis based on sentiment
                emoji = "✅" if label == "POSITIVE" else "❌"
                st.metric(label="Sentiment", value=f"{emoji} {label}")
                
            with col2:
                # Format score as a percentage
                st.metric(label="Confidence Score", value=f"{score:.2%}")
            
            # Visual indicator (Progress Bar)
            st.progress(score)
            
            if label == "POSITIVE":
                st.success(f"The AI is highly confident this is a Positive statement!")
                st.balloons() # Fun effect for positive results
            else:
                st.error(f"The AI detected a Negative tone in this text.")
                
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("Please enter some text to analyze.")
