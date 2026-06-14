# 📚 SmartShelf — Book Recommendation System
Live Demo:
https://smartshelf-hqnaorb8wgka4fbjvbfwpa.streamlit.app/

**ML-powered book recommender built with TF-IDF + Cosine Similarity**

Presented by: SmartShelf  
Team: Naushika Faridi & Siddhant Bhatt

---

## 🗂️ Project Structure

```
SmartShelf/
│
├── app.py                  ← Main Streamlit app  (THIS IS THE UI)
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
│
├── books.csv               ← Your dataset (copy it here!)
│   OR
├── books__3_.csv           ← Alternate dataset name
│
└── (auto-generated after first run)
    ├── similarity_matrix.pkl
    ├── tfidf_vectorizer.pkl
    └── books_cleaned.csv
```

---

## ⚙️ Setup — Step by Step

### Step 1 — Copy your dataset
Copy your `books.csv` (or `books__3_.csv`) into the **SmartShelf** folder.

### Step 2 — Install dependencies
Open Terminal / Command Prompt in the SmartShelf folder and run:

```bash
pip install -r requirements.txt
```

### Step 3 — Run the app
```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501** 🎉

---

## 🚀 Deploy to Streamlit Cloud (Free!)

This is the easiest way to deploy — takes about 5 minutes!

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "SmartShelf book recommender"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/smartshelf.git
git push -u origin main
```

### Step 2 — Deploy on Streamlit Cloud
1. Go to **https://share.streamlit.io**
2. Sign in with GitHub
3. Click **"New app"**
4. Select your repository → `app.py` → Click **Deploy**

That's it! Your app gets a public URL like:
`https://your-app.streamlit.app` 🌐

### ⚠️ Important for deployment
Since `similarity_matrix.pkl` is very large (~400MB), you have two options:

**Option A (Recommended):** Let the app rebuild it on first run.
Just don't push `.pkl` files to GitHub — the app detects this and rebuilds automatically.

**Option B:** Use Git LFS for large files:
```bash
git lfs install
git lfs track "*.pkl"
git add .gitattributes
git add *.pkl
git commit -m "add model files"
git push
```

---

## 🎮 How to Use the App

1. Open the app in browser
2. Type a book name in the search box (partial names work!)
3. Use the sidebar slider to choose 1–20 recommendations
4. Click **Search**
5. See your personalised recommendations with similarity scores
6. Download results as CSV if you want!

---

## 🤖 How the Model Works

```
User types book name
        ↓
Search dataset (exact → partial match)
        ↓
Get that book's TF-IDF vector
        ↓
Compute Cosine Similarity vs all 10,000 books
        ↓
Sort by similarity score (highest first)
        ↓
Return Top-N most similar books
```

**Algorithm:** Content-Based Filtering  
**Vectorizer:** TF-IDF (max 5000 features, unigrams + bigrams)  
**Similarity:** Cosine Similarity  
**Dataset:** Goodbooks-10k (Kaggle)

---

## 📦 Dependencies

| Package | Version | Why |
|---------|---------|-----|
| streamlit | ≥1.32 | Web UI framework |
| pandas | ≥1.5 | Data manipulation |
| numpy | ≥1.24 | Numerical ops |
| scikit-learn | ≥1.2 | TF-IDF + Cosine Similarity |

---

## 💡 Tips

- First run takes ~30 seconds to build the similarity matrix
- After first run, it loads instantly from the `.pkl` files
- The app auto-saves the model files so you don't recompute every time
- Works best with English book titles

---

*SmartShelf · Book Recommendation System · ML Project*
