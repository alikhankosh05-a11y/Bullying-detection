# 🛡️ Cyberbullying Detection NLP Project

**Multi-class classification of cyberbullying in text using modern NLP techniques**

---

## 📌 Overview

This project aims to build an intelligent **cyberbullying detection system** that not only identifies toxic content, but also **classifies** it into specific types of harm.  

It helps create safer online spaces by automatically detecting and categorizing harmful messages on social media, forums, and messaging platforms.

## 🎯 Objective

Develop a multi-class NLP model capable of detecting and classifying different forms of cyberbullying to support content moderation, online safety tools, and awareness platforms.

## 🧠 Target Classes

- **Age** — Bullying related to age
- **Ethnicity** — Racist or ethnic-targeted bullying
- **Gender** — Sexist or gender-based harassment
- **Religion** — Religious discrimination and hate
- **Other Cyberbullying** — Other forms of online harassment
- **Not Cyberbullying** — Safe / non-harmful text

## ✨ Key Features

- Multi-class text classification
- Modern NLP approach using Transformers (Hugging Face)
- Interactive web interface built with **Streamlit**
- Data exploration and visualization with Pandas, NumPy and Plotly
- Deep Learning model powered by **PyTorch**

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly
- **Deep Learning**: PyTorch
- **NLP Models**: Hugging Face Transformers

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/your-username/cyberbullying-nlp.git
cd cyberbullying-nlp

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the application
streamlit run app.py
