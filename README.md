# Assignment-3 Machine learning

# Emotion Detection from Short Text Messages

## Project Overview
This project focuses on **emotion detection in short text messages**. Each message is labeled with exactly one emotion from six possible categories: **anger, fear, joy, love, sadness, surprise**. The goal is to compare the performance of a classical machine learning pipeline with a transformer-based model that leverages context.

Short messages can often be vague or indirect, making this an interesting and challenging NLP problem. Emotion detection has practical applications in **chatbots, feedback analysis, and content moderation**.

---

## Learning Paradigm and Problem Type
- **Learning Paradigm:** Supervised learning  
- **Problem Type:** Multi-class classification  
- **Input:** Short English text messages  
- **Output:** One categorical emotion label  

---

## Dataset
- Source: [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) (HuggingFace)  
- Labels: `anger`, `fear`, `joy`, `love`, `sadness`, `surprise`  
- Pre-split into **train**, **validation**, and **test** sets  
- Structure: Unstructured text with categorical labels  

---

## Models and Frameworks

### Baseline Model
- **TF–IDF + Logistic Regression**
- TF–IDF converts text into numerical feature vectors.  
- Logistic Regression provides a simple, interpretable starting point.  

### Advanced Model
- **DistilBERT (Transformer)**
- Fine-tuned on the same dataset splits.  
- Captures contextual information and subtle tone shifts better than classical feature-based models.  

### Frameworks
- Baseline: **scikit-learn**  
- Advanced: **PyTorch + HuggingFace Transformers**

---

## Methodology
1. **Data Loading & Preprocessing:** Light cleaning of text (lowercasing, removing unnecessary characters).  
2. **Training Baseline:** TF–IDF feature extraction + Logistic Regression.  
3. **Training Transformer:** Fine-tune DistilBERT on the same dataset.  
4. **Evaluation:**  
   - Accuracy  
   - Macro-F1 score  
   - Confusion matrices  

5. **Analysis:** Compare which emotions are easier or harder to classify and identify patterns where each model struggles.

---

## Goal
- Compare performance between a classical ML pipeline and a transformer-based model.  
- Measure how much contextual understanding improves emotion detection in short messages.  

---

## Expected Outcome
- **DistilBERT** is expected to **outperform the baseline**, particularly on context-dependent emotions.  
- The comparison highlights the trade-off between **simple, interpretable models** and **contextual deep learning models**.

---

## Usage
1. In terminal 
   ```bash
   cd "pathname_of_desired_folder"
3. Clone this repository:
   ```bash
   git clone https://github.com/prayer-joe/Assignment-3_Machine-Learning.git
4. Open repository folder  
   ```bash
   cd Assignment-3_Machine-Learning
5. Initialize virtual enviroment
   ```bash
   python -m venv .venv
6. Activate virtual enviroment
   ```bash
   .venv\Scripts\activate
7. Install requirements
   ```bash
   pip install -r requirements.txt

Note: Use Python version 3.11.*

