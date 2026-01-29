# 🎬 Movie Recommender System (Mini Project)

A fast and accurate **Content-Based Movie Recommendation System** built with Python and Streamlit. This application uses the **TMDB 5000 Movies Dataset** to suggest movies based on plot summaries and genres.



## Features
* **Real-time Recommendations:** Get 5 similar movie suggestions instantly.
* **Smart Search:** Select from a dropdown of over 4,800 movies.
* **Advanced NLP:** Uses **TF-IDF Vectorization** to understand the "meaning" of movie plots rather than just matching simple keywords.
* **Mathematical Precision:** Employs **Cosine Similarity** to calculate the mathematical distance between different film profiles.

## Tech Stack
* **Framework:** [Streamlit](https://streamlit.io/) (Web UI)
* **Data Analysis:** [Pandas](https://pandas.pydata.org/)
* **Machine Learning:** [Scikit-learn](https://scikit-learn.org/) (TF-IDF & Cosine Similarity)
* **Language:** Python 3.x

## Project Structure
```text
.
├── app.py                  # Streamlit application script
├── tmdb_5000_movies.csv    # Dataset (Metadata for 5000 movies)
├── README.md               # Project documentation
└── requirements.txt        # Python dependencies
