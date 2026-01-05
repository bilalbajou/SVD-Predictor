# 📘 Documentation du Projet : Système de Recommandation SVD

Ce document fournit une documentation complète pour l'application de démonstration de système de recommandation basée sur la Décomposition en Valeurs Singulières (SVD), construite avec Python et Streamlit.

---

## 📑 Table des Matières
1. [Vue d'ensemble](#vue-densemble)
2. [Prérequis et Installation](#prérequis-et-installation)
3. [Lancement de l'Application](#lancement-de-lapplication)
4. [Guide d'Utilisation](#guide-dutilisation)
5. [Fonctionnement Technique (SVD)](#fonctionnement-technique-svd)
6. [Structure du Code](#structure-du-code)

---

## 1. Vue d'ensemble

L'application est un outil éducatif interactif conçu pour illustrer comment les systèmes de recommandation utilisent l'algèbre linéaire (spécifiquement la SVD) pour prédire les goûts des utilisateurs.

**Fonctionnalités Clés :**
*   **Matrice Interactive** : Visualisation des données utilisateurs/films.
*   **Paramètre $k$ Ajustable** : Contrôle du nombre de "concepts cachés" (facteurs latents) utilisés par le modèle.
*   **Prédictions en Temps Réel** : Recalcul instantané de la matrice complète lors de l'ajustement du modèle.
*   **Mise en Évidence Visuelle** : Identification claire des nouvelles recommandations (films non vus avec un fort potentiel d'appréciation).

---

## 2. Prérequis et Installation

### Prérequis
*   Python 3.8 ou supérieur
*   pip (gestionnaire de paquets Python)

### Installation

1.  **Cloner ou télécharger** les fichiers du projet.
2.  Ouvrez un terminal ou une invite de commande dans le dossier du projet.
3.  Installez les bibliothèques nécessaires :

```bash
pip install -r requirements.txt
```

*Contenu de `requirements.txt`:*
*   `streamlit` : Pour l'interface web.
*   `numpy` : Pour les calculs matriciels et l'algèbre linéaire (SVD).
*   `pandas` : Pour la manipulation et l'affichage des données.

---

## 3. Lancement de l'Application

Pour démarrer l'interface web, exécutez la commande suivante dans votre terminal :

```bash
streamlit run app.py
```

Une fois lancé, votre navigateur s'ouvrira automatiquement à l'adresse (généralement) : `http://localhost:8501`.

---

## 4. Guide d'Utilisation

L'interface est divisée en deux zones principales : la barre latérale pour la configuration et la zone principale pour la visualisation.

### Étape 1 : Observer la Matrice Originale
À gauche de l'écran principal, vous voyez la **"Matrice de Notes Originale"**.
*   Les lignes représentent les **Utilisateurs** (Alice, Bob, etc.).
*   Les colonnes représentent les **Films** (Action A, Comédie B, etc.).
*   Les valeurs sont les notes de 1 à 5.
*   **0** indique que le film n'a pas été vu/noté.

### Étape 2 : Configurer le Modèle
Dans la barre latérale (à gauche) :
*   Utilisez le curseur **"Nombre de Facteurs Latents (k)"**.
*   **k = 1** : Modèle très simple, ne capture que la tendance la plus globale.
*   **k = 4** : Modèle complexe, capable de reconstruire presque parfaitement les données d'origine mais risque de moins "généraliser".

### Étape 3 : Analyser les Recommandations
À droite de l'écran principal, observez la **"Matrice Reconstruite"**.
*   Les notes recalculées s'affichent.
*   **Cellules Vertes** : Ce sont les **Recommandations**.
    *   Le système a prédit une note élevée (> 2.5) pour un film que l'utilisateur n'avait pas vu (note originale 0).

---

## 5. Fonctionnement Technique (SVD)

Le cœur du système repose sur la **Décomposition en Valeurs Singulières** (Singular Value Decomposition).

### Le Concept
L'hypothèse est que les goûts des utilisateurs ne sont pas aléatoires mais dépendent d'un petit nombre de facteurs cachés (latents), comme "Genre Action", "Humour", "Romance", etc.

Mathématiquement, toute matrice $A$ peut être décomposée en :
$$A = U \Sigma V^T$$

*   **$A$** : Matrice Utilisateurs $\times$ Films.
*   **$U$** : Matrice Utilisateurs $\times$ Concepts. (Profil de l'utilisateur)
*   **$\Sigma$** : Force de chaque concept. (Importance du concept)
*   **$V^T$** : Matrice Concepts $\times$ Films. (Contenu du film)

### La Prédiction
En ne gardant que les **$k$** concepts les plus importants (troncature), on élimine le "bruit" et on force le modèle à deviner les valeurs manquantes en se basant sur les profils similaires trouvés dans les $k$ dimensions.

$$A_{k} \approx U_k \Sigma_k V^T_k$$

C'est cette matrice $A_k$ qui est affichée comme "Matrice Reconstruite".

---

## 6. Structure du Code

Le fichier principal est `app.py`. Voici sa structure simplifiée :

1.  **Imports & Config** : Chargement de Streamlit, Numpy, Pandas.
2.  **`get_initial_data()`** : Définit la petite base de données de test (hardcodée pour la démo).
3.  **Interface Sidebar** : Création du slider pour $k$.
4.  **Calcul SVD** :
    *   `np.linalg.svd(A)` : Effectue la décomposition.
    *   `np.dot(...)` : Effectue la multiplication matricielle pour reconstruire $A_{pred}$.
5.  **Affichage & Style** :
    *   Utilisation de `st.dataframe` avec `pandas.io.formats.style.Styler` pour colorer les cases.
    *   Logique conditionnelle : Si `original == 0` ET `prediction > 2.5`, alors couleur verte.

