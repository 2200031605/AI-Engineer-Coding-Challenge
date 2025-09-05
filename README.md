# AI Engineer Fresher - Coding Challenge

## 📊 Problem
We are given a dataset of **support emails**. The goal is to preprocess the emails and 
categorize them into groups (clusters) such as *login issues, billing issues, API integration*.

## 📂 Project Structure
- `data/` → contains the dataset  
- `src/preprocess.py` → text cleaning functions  
- `src/model.py` → clustering model using TF-IDF + KMeans  
- `notebooks/analysis.ipynb` → exploratory data analysis (EDA)  
- `requirements.txt` → dependencies  

## ⚙️ How to Run
```bash
# Clone repo
git clone https://github.com/your-username/AI-Engineer-Coding-Challenge.git
cd AI-Engineer-Coding-Challenge

# Install dependencies
pip install -r requirements.txt

# Run model
python src/model.py

# Open notebook
jupyter notebook notebooks/analysis.ipynb
```

## ✅ Output
- Preprocessed emails  
- Grouped into clusters (e.g., login, billing, integration)  
- Word frequency plots for insights  
