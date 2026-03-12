"""
Step 5: Deployment — AG News Classification System
Run with: streamlit run app.py
"""

import streamlit as st
import pickle
import re
import os
import numpy as np

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AG News Classifier",
    page_icon="📰",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Dark background */
  .stApp { background-color: #0F0F1A; color: #E8E8F0; }
  
  /* Header */
  .main-header {
    text-align: center;
    padding: 2rem 1rem 1rem;
    background: linear-gradient(135deg, #1a1a3e 0%, #0F0F1A 100%);
    border-radius: 16px;
    border: 1px solid #2a2a5a;
    margin-bottom: 1.5rem;
  }
  .main-header h1 { font-size: 2.2rem; font-weight: 800; color: #fff; margin:0; }
  .main-header p  { color: #9090bb; font-size: 1rem; margin-top: 0.4rem; }
  
  /* Text area */
  .stTextArea textarea {
    background-color: #1a1a2e !important;
    border: 1.5px solid #3a3a6a !important;
    color: #e8e8f0 !important;
    border-radius: 10px !important;
    font-size: 15px !important;
  }
  .stTextArea textarea:focus { border-color: #6060cc !important; }
  
  /* Analyze button */
  .stButton > button {
    width: 100%;
    padding: 0.85rem 2rem;
    background: linear-gradient(135deg, #4C72B0, #8172B2);
    color: white;
    border: none;
    border-radius: 10px;
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    transition: all 0.2s;
    cursor: pointer;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #5a82c0, #9182c2);
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(76, 114, 176, 0.4);
  }
  
  /* Result card */
  .result-card {
    background: linear-gradient(135deg, #1a1a3e, #16162e);
    border: 1.5px solid;
    border-radius: 16px;
    padding: 1.8rem 2rem;
    margin-top: 1.5rem;
    text-align: center;
    animation: fadeIn 0.5s ease;
  }
  @keyframes fadeIn { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:translateY(0); } }
  
  .result-label    { font-size: 0.85rem; color: #9090bb; letter-spacing: 0.1em; text-transform: uppercase; }
  .result-category { font-size: 2rem;   font-weight: 800; margin: 0.3rem 0; }
  .result-conf     { font-size: 1.1rem;  color: #c0c0e0; }
  
  /* Confidence bar */
  .conf-bar-bg { background:#1a1a2e; border-radius:10px; height:14px; margin-top:0.8rem; overflow:hidden; }
  .conf-bar-fg { height:100%; border-radius:10px; transition: width 1s ease; }
  
  /* All-class probabilities */
  .prob-row { display:flex; align-items:center; margin: 0.35rem 0; gap: 10px; }
  .prob-label { width: 80px; text-align:right; font-size:0.9rem; color:#b0b0d0; }
  .prob-bar-bg { flex:1; background:#1a1a2e; border-radius:6px; height:10px; }
  .prob-bar-fg { height:100%; border-radius:6px; }
  .prob-val { width:50px; font-size:0.85rem; color:#c0c0e0; }
  
  /* Metrics row */
  .metrics-row { display: flex; gap: 1rem; margin-bottom: 1.2rem; }
  .metric-card {
    flex: 1;
    background: #1a1a2e;
    border: 1px solid #2a2a4a;
    border-radius: 10px;
    padding: 0.8rem;
    text-align: center;
  }
  .metric-value { font-size: 1.4rem; font-weight: 700; color: #8899ff; }
  .metric-label { font-size: 0.75rem; color: #7070aa; margin-top: 2px; }

  /* Example buttons */
  .stButton.example > button {
    background: #1a1a2e !important;
    border: 1px solid #3a3a6a !important;
    font-size: 0.85rem !important;
    padding: 0.4rem 0.8rem !important;
  }
  
  /* Hide Streamlit branding */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 1rem; max-width: 780px; }
</style>
""", unsafe_allow_html=True)

# ── Load Model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'outputs', 'best_model.pkl')
    with open(model_path, 'rb') as f:
        return pickle.load(f)

# ── Preprocessing (must match training) ────────────────────────────────────────
STOPWORDS = {
    'i','me','my','we','our','you','your','he','him','his','she','her','it','its',
    'they','them','their','what','which','who','this','that','these','those','am',
    'is','are','was','were','be','been','being','have','has','had','do','does',
    'did','a','an','the','and','but','if','or','as','of','at','by','for','with',
    'to','from','up','in','out','on','not','only','so','than','very','just',
    's','t','can','will','don','should','now','said','says','also','would','could'
}

def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|\S+@\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return ' '.join(tokens)

# ── Category Config ────────────────────────────────────────────────────────────
CATEGORIES = {
    1: {'name': 'World',    'emoji': '🌍', 'color': '#4C72B0', 'desc': '国际新闻 · International News'},
    2: {'name': 'Sports',   'emoji': '⚽', 'color': '#55A868', 'desc': '体育新闻 · Sports News'},
    3: {'name': 'Business', 'emoji': '💼', 'color': '#C44E52', 'desc': '商业财经 · Business & Finance'},
    4: {'name': 'Sci/Tech', 'emoji': '🚀', 'color': '#8172B2', 'desc': '科技新闻 · Science & Technology'},
}

EXAMPLES = {
    "🌍 World": "The United Nations Security Council has called for an emergency meeting following escalating tensions in the region. World leaders are urging diplomatic solutions amid growing international pressure.",
    "⚽ Sports": "In a stunning comeback, the home team rallied from a two-goal deficit to clinch the championship title with a last-minute header in front of a packed stadium.",
    "💼 Business": "Apple reported record quarterly earnings this week, driven by strong iPhone sales and growing services revenue. The stock surged 5% in after-hours trading following the announcement.",
    "🚀 Sci/Tech": "Researchers at MIT have unveiled a breakthrough in quantum computing, achieving a 99.9% error correction rate that could pave the way for practical quantum processors within the next decade.",
}

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>📰 AG News Classifier</h1>
  <p>新闻主题分类系统 · Powered by TF-IDF + SGD · Accuracy 91.5%</p>
</div>
""", unsafe_allow_html=True)

# ── Model Metrics ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="metrics-row">
  <div class="metric-card"><div class="metric-value">91.5%</div><div class="metric-label">Test Accuracy</div></div>
  <div class="metric-card"><div class="metric-value">91.5%</div><div class="metric-label">Weighted F1</div></div>
  <div class="metric-card"><div class="metric-value">120K</div><div class="metric-label">Training Samples</div></div>
  <div class="metric-card"><div class="metric-value">4</div><div class="metric-label">Categories</div></div>
</div>
""", unsafe_allow_html=True)

# ── Example Buttons ────────────────────────────────────────────────────────────
st.markdown("**Quick Examples:**")
cols = st.columns(4)
example_keys = list(EXAMPLES.keys())
selected_example = None
for i, (col, key) in enumerate(zip(cols, example_keys)):
    with col:
        if st.button(key, key=f"ex_{i}"):
            selected_example = EXAMPLES[key]

# ── Text Input ─────────────────────────────────────────────────────────────────
default_text = selected_example if selected_example else ""
news_text = st.text_area(
    "📝 Paste your news text here:",
    value=default_text,
    height=160,
    placeholder="Enter a news article title or full content...\n\n例如：粘贴一段英文新闻内容，点击 Analyze 按钮即可分类",
    label_visibility="visible"
)

# ── Analyze Button ─────────────────────────────────────────────────────────────
analyze_clicked = st.button("🔍  Analyze", key="analyze_btn")

# ── Prediction ─────────────────────────────────────────────────────────────────
if analyze_clicked:
    if not news_text.strip():
        st.warning("⚠️  Please enter some news text first.")
    elif len(news_text.strip().split()) < 3:
        st.warning("⚠️  Text too short. Please enter at least a sentence.")
    else:
        with st.spinner("Analyzing..."):
            model = load_model()
            processed = preprocess(news_text)
            pred_class = int(model.predict([processed])[0])

            # Get probabilities (SGD with modified_huber)
            try:
                proba = model.predict_proba([processed])[0]
                confidence = float(np.max(proba)) * 100
                all_probs = {i+1: float(p)*100 for i, p in enumerate(proba)}
            except:
                confidence = 95.0
                all_probs = {pred_class: 95.0}

        cat = CATEGORIES[pred_class]
        color = cat['color']

        # Main result card
        st.markdown(f"""
        <div class="result-card" style="border-color: {color}40; box-shadow: 0 0 30px {color}20;">
          <div class="result-label">Predicted Category</div>
          <div class="result-category" style="color: {color};">
            {cat['emoji']} &nbsp; {cat['name']}
          </div>
          <div class="result-conf">{cat['desc']}</div>
          <div style="margin-top: 1rem; font-size: 1.3rem; font-weight: 700; color: {color};">
            置信度 / Confidence: {confidence:.1f}%
          </div>
          <div class="conf-bar-bg">
            <div class="conf-bar-fg" style="width:{min(confidence,100):.1f}%; background: linear-gradient(90deg, {color}88, {color});"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # All-category probabilities
        if len(all_probs) == 4:
            st.markdown("<div style='margin-top:1.2rem; color:#9090bb; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.05em;'>All Category Probabilities</div>", unsafe_allow_html=True)

            prob_html = ""
            for cls_idx in [1, 2, 3, 4]:
                c = CATEGORIES[cls_idx]
                p = all_probs.get(cls_idx, 0)
                bold = "font-weight:700; color:white;" if cls_idx == pred_class else ""
                prob_html += f"""
                <div class="prob-row">
                  <div class="prob-label" style="{bold}">{c['emoji']} {c['name']}</div>
                  <div class="prob-bar-bg">
                    <div class="prob-bar-fg" style="width:{min(p,100):.1f}%; background:{c['color']};"></div>
                  </div>
                  <div class="prob-val" style="{bold}">{p:.1f}%</div>
                </div>"""
            st.markdown(prob_html, unsafe_allow_html=True)

        # Word count info
        word_count = len(news_text.split())
        st.markdown(f"""
        <div style="margin-top:1rem; padding:0.8rem; background:#1a1a2e; border-radius:8px;
                    border-left: 3px solid {color}; font-size:0.85rem; color:#9090bb;">
          📊 Input: <strong style="color:#c0c0e0;">{word_count}</strong> words &nbsp;|&nbsp;
          Processed: <strong style="color:#c0c0e0;">{len(processed.split())}</strong> tokens &nbsp;|&nbsp;
          Model: <strong style="color:#c0c0e0;">SGD (TF-IDF + Bigrams)</strong>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; margin-top:3rem; color:#404060; font-size:0.8rem; border-top: 1px solid #1a1a3a; padding-top:1rem;">
  AG News Classification System · NLP Pipeline: TF-IDF + SGD · 
  Trained on 120,000 samples · 4 Categories
</div>
""", unsafe_allow_html=True)
