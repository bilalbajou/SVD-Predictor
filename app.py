import streamlit as st
import numpy as np
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="Système de Recommandation SVD",
    page_icon="🎬",
    layout="wide"
)

# --- CSS Styling for Premium Look ---
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main-header {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        color: #333;
        text-align: center;
        padding-bottom: 20px;
    }
    .block-container {
        padding-top: 2rem;
    }
    .highlight-rec {
        background-color: #d1e7dd;
        color: #0f5132;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- 1. Data Initialization ---
def get_initial_data():
    # Users vs Movies Matrix
    # Movies: Action A, Action B, Sci-Fi A, Comédie A, Comédie B
    # Users: 
    # U1 (Action Fan), U2 (Action Fan), 
    # U3 (Comedy Fan), U4 (Comedy Fan), 
    # U5 (Mixed/Neutral)
    
    movies = ["Action A", "Action B", "Sci-Fi A", "Comédie A", "Comédie B"]
    users = ["Alice", "Bob", "Charlie", "David", "Eve"]
    
    # Ratings (0 = Not Seen)
    data = np.array([
        [5, 4, 5, 0, 0],  # Alice: Loves Action, hasn't seen Comedies
        [4, 5, 4, 0, 1],  # Bob: Loves Action, disliked one Comedy
        [0, 0, 1, 5, 5],  # Charlie: Haven't seen Actions (except 1), Loves Comedy
        [1, 0, 0, 4, 5],  # David: Dislikes Action, Loves Comedy
        [3, 0, 3, 3, 0],  # Eve: Has seen a mix
    ])
    
    df = pd.DataFrame(data, index=users, columns=movies)
    return df, users, movies

df_original, users_list, movies_list = get_initial_data()

# --- 2. Sidebar Controls ---
st.sidebar.title("⚙️ Configuration")
st.sidebar.markdown("Le **Nombre de Facteurs Latents (k)** détermine combien de *thèmes cachés* (comme 'Action' ou 'Romance') le modèle utilise pour reconstruire les préférences.")

k_max = min(df_original.shape) - 1
k = st.sidebar.slider(
    "Nombre de Facteurs Latents (k)",
    min_value=1,
    max_value=k_max,
    value=2,
    help="Plus k est élevé, plus la reconstruction est fidèle à l'original. Plus k est bas, plus le système généralise."
)

st.sidebar.markdown("---")
st.sidebar.info(
    """
    **Guide Rapide :**
    1. Observez la matrice originale (trous = 0).
    2. Ajustez `k` pour voir comment la SVD remplit les trous.
    3. Les cases vertes sont les **recommandations**.
    """
)

# --- 3. Main Content ---
st.title("🎬 Système de Recommandation par SVD")
st.markdown("Ce démonstrateur illustre comment la **Décomposition en Valeurs Singulières (SVD)** peut prédire les notes manquantes d'un utilisateur en découvrant des structures cachées dans les données.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1️⃣ Matrice de Notes Originale")
    st.markdown("Voici les notes données par les utilisateurs. **0** signifie que le film n'a pas été vu.")
    st.dataframe(df_original.style.format("{:.0f}"), use_container_width=True)

# --- 4. SVD Application ---
# Convert dataframe to numpy array
A = df_original.values
U, S, Vt = np.linalg.svd(A, full_matrices=False)

# Truncate to k factors
U_k = U[:, :k]
S_k = np.diag(S[:k])
Vt_k = Vt[:k, :]

# Reconstruct Matrix
A_pred = np.dot(np.dot(U_k, S_k), Vt_k)
df_pred = pd.DataFrame(A_pred, index=users_list, columns=movies_list)

# --- 5. Highlighting Logic ---
def highlight_recommendations(val, original_val):
    # Highlight if original was 0 (unseen) and predicted rating is high (> 2.5)
    # Using a simple heuristic for demo purposes
    if original_val == 0 and val > 2.5:
        return 'background-color: #d4edda; color: #155724; font-weight: bold'
    return ''

# Apply styling
# We need to iterate over the DataFrame to apply styles based on the *original* dataframe values
# Pandas Styler `apply` works column by column or row by row (or elementwise but without context of other dfs easily)
# So we create a style function that uses the global `df_original` (in this scope) or index matching.

# Optimized way: Create a styler object
styler = df_pred.style.format("{:.2f}")

def style_df(df_predicted):
    # Create a DataFrame of CSS strings
    df_styles = pd.DataFrame('', index=df_predicted.index, columns=df_predicted.columns)
    for row in df_predicted.index:
        for col in df_predicted.columns:
            orig_val = df_original.loc[row, col]
            pred_val = df_predicted.loc[row, col]
            if orig_val == 0 and pred_val > 2.5: # Recommendation criteria
                df_styles.loc[row, col] = 'background-color: #d1e7dd; color: #0f5132; font-weight: bold; border: 1px solid #badbcc'
            elif orig_val != 0:
                 df_styles.loc[row, col] = 'color: #666;' # Dim known ratings slightly
    return df_styles

styler = styler.apply(lambda _: style_df(df_pred), axis=None)

with col2:
    st.subheader(f"2️⃣ Matrice Reconstruite (k={k})")
    st.markdown("Les valeurs prédites pour les films non vus sont mises en évidence en **vert** si elles sont prometteuses (>2.5).")
    st.dataframe(styler, use_container_width=True)

# --- 6. Explanations & Pedagogical Section ---
st.markdown("---")
st.header("📚 Comprendre la Magie (SVD)")

with st.expander("🔍 Qu'est-ce qui se passe 'sous le capot' ?", expanded=True):
    st.markdown(r"""
    La SVD décompose la matrice des notes $A$ en trois matrices plus simples : $A \approx U \cdot \Sigma \cdot V^T$.
    
    1.  **$U$ (Utilisateurs $\times$ Facteurs)** : Représente l'affinité des utilisateurs pour les "thèmes cachés".
    2.  **$\Sigma$ (Force des Facteurs)** : Indique l'importance de chaque thème caché.
    3.  **$V^T$ (Facteurs $\times$ Films)** : Indique à quel point un film appartient à un thème caché.
    
    En gardant seulement les **$k$** premiers facteurs (via le curseur), on force l'algorithme à résumer les goûts en $k$ concepts principaux.
    
    *   Si **$k$ est petit** (ex: 1 ou 2), le modèle capture les grandes tendances (Gros films d'action vs Comédies romantiques).
    *   Si **$k$ est grand**, le modèle mémorise les détails spécifiques et le "bruit" des données individuelles.
    """)

st.info("💡 **Notez bien :** Les recommandations ('cellules vertes') apparaissent là où l'utilisateur n'avait rien noté (0) mais où le modèle, basé sur les profils similaires, prédit une note élevée.")
