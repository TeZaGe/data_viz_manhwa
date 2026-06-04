# Manhwa Data Explorer & Recommender

![Python](https://img.shields.io/badge/Python-3.14+-blue.svg?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B.svg?style=for-the-badge&logo=Streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![GraphQL](https://img.shields.io/badge/GraphQL-E10098.svg?style=for-the-badge&logo=graphql&logoColor=white)

> Un tableau de bord interactif combinant Data Engineering, Machine Learning (NLP) et Data Visualization pour explorer l'univers des Manhwas.

[**Voir la Live Demo**]https://datavizmanhwa.streamlit.app/) 

---

## Aperçu du Projet

Ce projet personnel de bout-en-bout a pour but de cartographier le marché du Manhwa en récupérant les données des œuvres les plus populaires, et de fournir aux lecteurs un outil intelligent pour découvrir de nouvelles séries. 


### Fonctionnalités Principales

* **Moteur de Recommandation (NLP) :** Algorithme de filtrage basé sur le contenu (*Content-Based Filtering*). Utilisation de **TF-IDF** et de la **Similarité Cosinus** sur les synopsis, genres et tags pour trouver les œuvres mathématiquement les plus proches.
* **Fiches Détaillées :** Moteur de recherche intégrant l'affichage dynamique des métadonnées (statut, popularité, note moyenne, couvertures).
* **Data Visualization :** Graphiques interactifs (Plotly) permettant d'analyser les tendances du marché, la répartition par genres, et la distribution de popularité en échelle logarithmique.

---

## Stack Technique

| Domaine | Outils & Bibliothèques |
| :--- | :--- |
| **Collecte & Nettoyage (ETL)** | `requests`, `pandas`, API GraphQL (AniList) |
| **Machine Learning (NLP)** | `scikit-learn` (TfidfVectorizer, cosine_similarity) |
| **Visualisation & UI** | `streamlit`, `plotly.express` |

---

## 📂 Structure du Projet

```text
data_viz_manhwa/
│
├── notebooks/                  # Phase d'exploration (Tests API, nettoyage)
│   └── scraping_manhwa.ipynb   # Script de collecte massive (GraphQL)
│
├── app_streamlit/              # Code source de l'application Web
│   ├── app.py                  # Fichier principal Streamlit (UI + Logique)
│   └── manhwa_dataset.csv      # Base de données formatée générée par le scraper
│
├── .gitignore                  # Fichiers ignorés par Git (venv, pycache...)
├── requirements.txt            # Dépendances du projet
└── README.md                   # Ce fichier
```

---
## Installation & Utilisation 
Si vous souhaitez faire tourner le projet sur votre machine locale :

1. Cloner le dêpot
```bash
git clone [https://github.com/TeZaGe/data_viz_manhwa.git](https://github.com/TeZaGe/data_viz_manhwa.git)
cd data_viz_manhwa
```

2. Créer et activer un environnement virtuel
```bash
python -m venv venv

# Sur Windows :
.\venv\Scripts\activate
# Sur Mac/Linux :
source venv/bin/activate
```

3. Installer les dépendances
```bash
pip install -r requirements.txt
```

4. Lancer l'application
```bash
cd app_streamlit
streamlit run app.py
```

L'application sera accessible depuis votre navigateur à l'adresse : http://localhost:8501.


