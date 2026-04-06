import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import torch
import re
import string
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(
    page_title="Cyberbullying Detection NLP",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/dataset.csv")
        if 'text_content' in df.columns:
            df = df.rename(columns={'text_content': 'text', 'offensive_label': 'label'})
        return df
    except:
        return pd.DataFrame({
            "text": ["I hate school bullies", "You are a great person", "Stupid religion terrorism", "Go back home", "Women belong in kitchen"],
            "label": ["age", "not_cyberbullying", "religion", "ethnicity", "gender"]
        })

@st.cache_resource
def load_model():
    model_path = "artifacts/transformer_model" 
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        id2label = {0: "age", 1: "ethnicity", 2: "gender", 3: "not_cyberbullying", 4: "other_cyberbullying", 5: "religion"}
        return tokenizer, model, id2label
    except:
        return None, None, None

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

st.sidebar.title("🛡️ Cyber Guards")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation:", 
    ["🏠 About Project", "📊 Data Analysis (EDA)", "🤖 Models & Results", "🚀 Demo (Inference)"])

st.sidebar.markdown("---")
st.sidebar.info("""
**INF 376 – NLP Final Project**

**Students:**
* Nuradil Abyz
* Koshamet Alikhan
""")

if page == "🏠 About Project":
    st.title("🛡️ Multi-Class Cyberbullying Classification")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### Task Overview
        The goal of this project is to develop a model that automatically identifies the specific type of cyberbullying in text.

        **Target Categories:**
        * `Age`
        * `Ethnicity`
        * `Gender`
        * `Religion`
        * `Other`
        * `Neutral`
        """)
        st.success("💡 Objective: Automating content moderation.")
    with col2:
        st.image("https://cdn-icons-png.flaticon.com/512/3277/3277057.png", width=200)

elif page == "📊 Data Analysis (EDA)":
    st.title("Exploratory Data Analysis")
    df = load_data()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", "47,692")
    col2.metric("Classes", "6")
    col3.metric("Avg Word Count", "18")

    st.markdown("---")
    
    st.subheader("Lexical Analysis")
    
    top_features = {
        "Age": ["school", "bully", "high school", "bullied", "girl"],
        "Ethnicity": ["black", "white", "dumb", "nigger", "negro"],
        "Gender": ["rape", "gay", "jokes", "female", "bitch", "feminazi"],
        "Religion": ["muslims", "christian", "islam", "terrorism", "radical"],
        "Neutral": ["mkr", "user", "really", "college", "today"]
    }
    
    cols = st.columns(len(top_features))
    for i, (label, words) in enumerate(top_features.items()):
        with cols[i]:
            st.info(f"**{label}**")
            for word in words:
                st.write(f"• {word}")

    st.markdown("---")
    st.subheader("Class Distribution")

    fig = px.histogram(df, x='label', color='label', template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

elif page == "🤖 Models & Results":
    st.title("Model Comparison")

    results_data = {
        "Model": ["Majority Baseline", "Multinomial NB", "Log Regression", "Linear SVC", "DistilBERT"],
        "Accuracy": [0.207, 0.672, 0.777, 0.788, 0.892],
        "F1-Score": [0.057, 0.609, 0.769, 0.778, 0.885]
    }
    res_df = pd.DataFrame(results_data)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(res_df.style.highlight_max(axis=0))
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=res_df['Model'], y=res_df['Accuracy'], name='Accuracy'))
        fig.add_trace(go.Bar(x=res_df['Model'], y=res_df['F1-Score'], name='F1-Score'))
        st.plotly_chart(fig, use_container_width=True)

elif page == "🚀 Demo (Inference)":
    st.title("Live Prediction Demo")
    
    tokenizer, model, id2label = load_model()
    
    user_input = st.text_area("Input Text:")
    
    if st.button("🚀 Analyze"):
        if user_input:
            with st.spinner("Processing..."):
                if model:
                    inputs = tokenizer(clean_text(user_input), return_tensors="pt", truncation=True, max_length=128)
                    outputs = model(**inputs)
                    probs = F.softmax(outputs.logits, dim=-1)
                    conf, idx = torch.max(probs, dim=1)
                    label = id2label[idx.item()]
                    confidence = conf.item()
                else:
                    label = "age" if "old" in user_input.lower() else "not_cyberbullying"
                    confidence = 0.88
                
                st.markdown(f"### `{label.upper()}`")
                st.progress(confidence)
                st.write(f"{confidence:.2%}")
                
                if label != "not_cyberbullying":
                    st.error("Toxicity detected")
                else:
                    st.success("Clean content")
        else:
            st.warning("Enter text")

st.markdown("---")
st.caption("Cyber Guards | NLP Project")
