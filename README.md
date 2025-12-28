# 🎥 Hybrid Movie Recommendation System

A dual-engine movie recommendation system that leverages both **Collaborative Filtering** (using SVD) and **Content-Based Filtering** (using Genome Tags) to provide highly relevant and personalized movie suggestions.

## 🚀 Overview

This project implements a hybrid recommendation strategy:
1.  **Collaborative Filtering (SVD):** Predicts how a user might rate a movie based on historical data of similar users.
2.  **Content-Based Filtering (Tag Relevance):** Filters and ranks movies based on detailed "genome tags" (e.g., 'space', 'romance', 'action') and their relevance scores.
3.  **Hybrid Scoring:** Combines both scores using a weighted alpha parameter ($\alpha$) to balance between personal preference and tag accuracy.

Built with **Python**, **Streamlit**, and the **Scikit-Surprise** library.

---

## 🛠️ Tech Stack

- **UI/Framework:** [Streamlit](https://streamlit.io/)
- **Data Manipulation:** Pandas, NumPy
- **Recommendation Engine:** [Scikit-Surprise](https://surpriselib.com/) (SVD Algorithm)
- **Dataset:** [MovieLens 20M Dataset](https://grouplens.org/datasets/movielens/20m/)

---

## 📁 Project Structure

```text
.
├── ml-20m/                    # MovieLens 20M Dataset files
├── app.py                     # Streamlit Web Application
├── system.ipynb               # Model training & exploration notebook
├── recommentation_system.pkl  # Pre-trained SVD model
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
```

---

## ⚙️ Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/movie-recommendation-system.git
cd movie-recommendation-system
```

### 2. Install Dependencies
It is recommended to use a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Dataset Setup
Ensure the `ml-20m` folder is present in the root directory and contains:
- `ratings.csv`
- `movies.csv`
- `genome-tags.csv`
- `genome-scores.csv`

### 4. Run the Application
Start the Streamlit interface:
```bash
streamlit run app.py
```

---

## 🎮 How it Works

1.  **Select User ID:** Input a valid user ID from the MovieLens dataset.
2.  **Enter Tag:** Type a keyword or tag (e.g., *sci-fi, animation, space, war*).
3.  **Adjust Weights ($\alpha$):**
    - High $\alpha$ (e.g., 0.8): Prioritizes the user's predicted personal preference (Collaborative Filtering).
    - Low $\alpha$ (e.g., 0.2): Prioritizes how well the movie matches the specific tag (Content-Based).
4.  **View Results:** The system generates a ranked list of movies the user hasn't seen yet, showing their predicted rating and tag relevance.

---

## 📊 Model Performance
The collaborative filtering engine is powered by **SVD (Singular Value Decomposition)**, achieving a competitive **RMSE** (Root Mean Square Error) during validation (approx. 0.78 on the ml-20m dataset).

## 📝 License
This project is for educational purposes. The dataset used is provided by GroupLens Research.
