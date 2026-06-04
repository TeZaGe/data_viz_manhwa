import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import os

# ---CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="Manhwa Recommender", page_icon="📖", layout="wide")

# ---CHARGEMENT DES DONNÉES ET DU MODÈLE ---
@st.cache_data
def load_data():
    # Charge le CSV que nous avons créé à l'étape précédente
    dossier_actuel = os.path.dirname(os.path.abspath(__file__))
    chemin_fichier = os.path.join(dossier_actuel, "manhwa_dataset.csv")
    df = pd.read_csv(chemin_fichier)
    df['combined_features'] = df['genres'].fillna('') + " " + df['tags'].fillna('') + " " + df['description'].fillna('')
    return df

@st.cache_resource
def build_model(df):
    # Calcule la matrice TF-IDF une seule fois
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

# Chargement effectif
df = load_data()
cosine_sim = build_model(df)

# ---FONCTION DE RECOMMANDATION ---
def get_recommendations(title, df, cosine_sim, top_n=5):
    try:
        idx = df[df['title'].str.lower() == title.lower()].index[0]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        top_indices = [i[0] for i in sim_scores[1:top_n+1]]
        top_scores = [i[1] for i in sim_scores[1:top_n+1]]
        
        result_df = df.iloc[top_indices].copy()
        result_df['similarity'] = [f"{round(score * 100, 1)}%" for score in top_scores]
        return result_df
    except IndexError:
        return pd.DataFrame()

# ---INTERFACE UTILISATEUR ---

st.title("L'Univers du Manhwa : Analyse & Recommandation")
st.markdown("Découvrez de nouvelles œuvres basées sur vos lectures préférées, propulsé par l'IA et les données d'AniList.")

# Création de deux onglets
tab1, tab2 = st.tabs(["Moteur de Recommandation", "Statistiques Globales"])

with tab1:
    st.subheader("Explorateur de Manhwa")
    
    # --- LA MAGIE EST ICI : Fonction de callback ---
    # Cette fonction est appelée quand on clique sur un bouton de recommandation
    def changer_manhwa(nouveau_titre):
        st.session_state.manhwa_selector = nouveau_titre

    # 1. Sélection du Manhwa (On ajoute le paramètre 'key' pour le lier au Session State)
    liste_manhwas = df['title'].tolist()
    manhwa_choisi = st.selectbox(
        "Recherchez et sélectionnez un Manhwa :", 
        [""] + liste_manhwas,
        key="manhwa_selector" # <-- Très important !
    )
    
    if manhwa_choisi != "":
        info_m = df[df['title'] == manhwa_choisi].iloc[0]
        
        st.write("---")
        
        # --- SECTION DETAILS ---
        col_img, col_text, col_stats = st.columns([1, 2, 1]) 
        
        with col_img:
            if 'image_url' in info_m and pd.notna(info_m['image_url']) and info_m['image_url'] != "":
                st.image(info_m['image_url'], use_container_width=True)
            else:
                st.info("🖼️ Aucune affiche disponible")
        
        with col_text:
            st.title(f"{info_m['title']}")
            
            genres_list = info_m['genres'].split(',') if pd.notna(info_m['genres']) else []
            badges = " ".join([f"**[{g.strip()}]**" for g in genres_list])
            st.markdown(f"**Genres :** {badges}")
            
            st.markdown("### 📝 Synopsis")
            clean_description = str(info_m['description']).replace('<br>', '\n').replace('<i>', '').replace('</i>', '')
            st.info(clean_description if clean_description != 'nan' else "Aucune description disponible.")

        with col_stats:
            st.markdown("### 📊 Statistiques")
            st.metric("Note Moyenne", f"⭐ {info_m['score']}/100")
            st.metric("Rang de Popularité", f"🏆 #{info_m['popularity_rank']}")
            st.metric("Membres", f"👤 {info_m['popularity_count']:,}")
            st.markdown(f"**Statut :** `{info_m['status']}`")
            
            st.markdown("**Tags principaux :**")
            tags_list = info_m['tags'].split(',')[:10] if pd.notna(info_m['tags']) else []
            st.caption(", ".join(tags_list))

        # --- SECTION RECOMMANDATIONS ---
        st.write("---")
        st.subheader(f"✨ Si vous avez aimé '{manhwa_choisi}', vous devriez lire :")
        
        recos = get_recommendations(manhwa_choisi, df, cosine_sim, top_n=5)
        
        if not recos.empty:
            cols_reco = st.columns(5)
            for i, row in enumerate(recos.itertuples()):
                with cols_reco[i]:
                    st.success(f"{row.similarity} Match")
                    
                    if hasattr(row, 'image_url') and pd.notna(row.image_url) and row.image_url != "":
                        st.image(row.image_url, use_container_width=True)
                        
                    st.markdown(f"**{row.title}**")
                    st.caption(f"⭐ {row.score}/100")
                    short_genres = row.genres.split(',')[:2] if pd.notna(row.genres) else []
                    st.write(" / ".join(short_genres))
                    
                    # --- LE BOUTON INTERACTIF EST ICI ---
                    # On utilise on_click pour appeler la fonction et args pour lui passer le titre
                    st.button(
                        "Voir les détails", 
                        key=f"btn_{row.id}", 
                        on_click=changer_manhwa, 
                        args=(row.title,)
                    )
        else:
            st.error("Aucune recommandation trouvée.")





with tab2:
    st.subheader("Vue d'ensemble du marché du Manhwa")

    # --- 1. TOP 10 DYNAMIQUE PAR GENRE ---
    st.markdown("### 🏆 Top 10 des Manhwas")

    # Étape A : Extraire tous les genres uniques de la base de données
    tous_les_genres = set()
    for genres_str in df['genres'].dropna():
        for g in genres_str.split(','):
            if g.strip(): # S'assurer que ce n'est pas vide
                tous_les_genres.add(g.strip())
    liste_genres_uniques = sorted(list(tous_les_genres))

    # Étape B : Créer le sélecteur
    genre_filtre = st.selectbox("Filtrer le classement par genre :", ["Tous les genres"] + liste_genres_uniques)

    # Étape C : Filtrer le DataFrame
    if genre_filtre == "Tous les genres":
        df_top = df.nlargest(10, 'popularity_count')
    else:
        # On cherche le genre spécifique dans la chaîne de caractères
        df_top = df[df['genres'].str.contains(genre_filtre, na=False, case=False)].nlargest(10, 'popularity_count')

    if not df_top.empty:
        fig_top = px.bar(
            df_top, x='popularity_count', y='title', orientation='h',
            color='score', color_continuous_scale='Viridis',
            text_auto='.2s' # Affiche les nombres de manière compacte (ex: 120k)
        )
        # Trier du plus grand au plus petit (de haut en bas)
        fig_top.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_top, use_container_width=True)
    else:
        st.warning(f"Aucun manhwa trouvé pour le genre '{genre_filtre}'.")

    st.write("---")

    # --- 2. GRAPHIQUES SECONDAIRES (Camembert et Classement des Genres) ---
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📈 Statut de parution")
        status_counts = df['status'].value_counts().reset_index()
        status_counts.columns = ['Status', 'Count']
        
        fig_status = px.pie(
            status_counts, values='Count', names='Status', hole=0.4
        )
        fig_status.update_traces(
            textinfo='percent+label',
            hovertemplate="<b>%{label}</b><br>Nombre d'œuvres : %{value}<extra></extra>"
        )
        st.plotly_chart(fig_status, use_container_width=True)
        
    with col2:
        st.markdown("### Genres les plus représentés")
        # Utilisation de 'explode' pour compter les genres séparés par des virgules
        genres_series = df['genres'].dropna().str.split(',').explode().str.strip()
        genres_series = genres_series[genres_series != ""] # Retirer les valeurs vides
        top_genres = genres_series.value_counts().head(10).reset_index()
        top_genres.columns = ['Genre', 'Count']
        
        fig_genres = px.bar(
            top_genres, x='Count', y='Genre', orientation='h',
            color='Count', color_continuous_scale='Sunset'
        )
        fig_genres.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_genres, use_container_width=True)

    st.write("---")

    # --- 3. RÉPARTITION DE LA POPULARITÉ GLOBALE ---
    st.markdown("### Répartition de la popularité")
    st.caption("Distribution du nombre de membres ayant ajouté ces œuvres à leurs listes (Aperçu de la concentration du marché).")

    # Histogramme pour montrer la distribution
    fig_pop = px.histogram(
        df, x='popularity_count', nbins=50,
        labels={'popularity_count': "Nombre de membres l'ayant ajouté", 'count': "Nombre d'œuvres"},
        color_discrete_sequence=['#636EFA']
    )
    # L'axe Y est log-transformé car Solo Leveling écrase souvent tout le reste du graphique
    fig_pop.update_layout(yaxis_type="log", yaxis_title="Nombre d'œuvres (Échelle Log)")
    st.plotly_chart(fig_pop, use_container_width=True)