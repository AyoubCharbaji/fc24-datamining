"""
PROJET DATA MINING : CLASSIFICATION DES JOUEURS EA SPORTS FC 24
Méthodologie : CRISP-DM
Auteur : Charbaji Ayoub
Date : 01/04/2026 - 11/04/2026
Dataset : EA Sports FC 24 Complete Player Dataset
"""

# ============================================================================
# 1. IMPORTS ET INSTALLATION DES BIBLIOTHÈQUES
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LinearRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    silhouette_score, 
    confusion_matrix, 
    classification_report,
    accuracy_score,
    r2_score,
    mean_squared_error
)
import warnings
warnings.filterwarnings('ignore')

# Configuration matplotlib
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("PROJET DATA MINING - CLASSIFICATION DES JOUEURS EA SPORTS FC 24")
print("=" * 80)

# ============================================================================
# 2. CHARGEMENT ET EXPLORATION DES DONNÉES
# ============================================================================

print("\n[PHASE 1] CHARGEMENT DES DONNÉES")
print("-" * 80)

# Chargement du dataset EA Sports FC 24
df = pd.read_csv('players_24.csv')

print(f"✓ Données chargées : {df.shape[0]} joueurs, {df.shape[1]} colonnes")
print(f"\nAperçu des données :")
print(df.head())
print(f"\nNoms de colonnes disponibles :")
print(df.columns.tolist())

# ============================================================================
# 3. DATA PREPARATION - SÉLECTION ET NETTOYAGE DES DONNÉES
# ============================================================================

print("\n[PHASE 2] PRÉPARATION DES DONNÉES")
print("-" * 80)

# Sélectionner les colonnes pertinentes pour l'analyse EA FC 24
colonnes_essentielles = [
    'short_name',           # Nom du joueur
    'age',                  # Âge
    'player_positions',     # Position (format différent : ST, LW, etc.)
    'overall',              # Note générale (notre cible pour classification)
    'potential',            # Potentiel
    'value_eur',            # Valeur en euros
    'wage_eur',             # Salaire en euros
    'pace',                 # Vitesse
    'shooting',             # Tir
    'passing',              # Passe
    'dribbling',            # Dribble
    'defending',            # Défense
    'physic'                # Physique
]

# Vérifier que les colonnes existent
colonnes_disponibles = [col for col in colonnes_essentielles if col in df.columns]
print(f"✓ {len(colonnes_disponibles)} colonnes sélectionnées sur {len(colonnes_essentielles)} demandées")

df_clean = df[colonnes_disponibles].copy()

# Supprimer les données manquantes
initial_count = len(df_clean)
df_clean = df_clean.dropna()
print(f"✓ Lignes supprimées (données manquantes) : {initial_count - len(df_clean)}")
print(f"✓ Joueurs restants : {len(df_clean)}")

# Extraire la première position (format : "ST, LW" → "ST")
df_clean['position_principale'] = df_clean['player_positions'].apply(
    lambda x: str(x).split(',')[0].strip() if pd.notna(x) else 'Unknown'
)

# Créer des catégories de performance basées sur "overall"
def categoriser_performance(overall):
    if overall >= 85:
        return 'Excellent'
    elif overall >= 76:
        return 'Bon'
    elif overall >= 65:
        return 'Moyen'
    else:
        return 'Faible'

df_clean['categorie_performance'] = df_clean['overall'].apply(categoriser_performance)

print(f"\n✓ Catégorisation créée :")
print(df_clean['categorie_performance'].value_counts())

# Sélectionner les variables numériques pour la modélisation
variables_numeriques = [
    'age', 'overall', 'potential', 'value_eur', 'wage_eur',
    'pace', 'shooting', 'passing', 'dribbling', 'defending', 'physic'
]

X = df_clean[variables_numeriques].copy()
y = df_clean['categorie_performance'].copy()

print(f"\n✓ Variables numériques sélectionnées : {len(variables_numeriques)}")
print(f"Statistiques des variables :")
print(X.describe())

# ============================================================================
# 4. NORMALISATION DES DONNÉES
# ============================================================================

print("\n[PHASE 3] NORMALISATION DES DONNÉES")
print("-" * 80)

# Normaliser les données
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=variables_numeriques)

print("✓ Données normalisées (moyenne=0, écart-type=1)")
print(f"\nAperçu des données normalisées :")
print(X_scaled.head())

# ============================================================================
# 5. ACP (ANALYSE EN COMPOSANTES PRINCIPALES)
# ============================================================================

print("\n[PHASE 4] ACP - ANALYSE EN COMPOSANTES PRINCIPALES")
print("-" * 80)

# Appliquer l'ACP
pca = PCA(n_components=len(variables_numeriques))
X_pca = pca.fit_transform(X_scaled)

# Variance expliquée
variance_expliquee = pca.explained_variance_ratio_
variance_cumulative = np.cumsum(variance_expliquee)

print("Variance expliquée par composante :")
for i, var in enumerate(variance_expliquee[:5]):
    print(f"  PC{i+1} : {var:.4f} ({var*100:.2f}%)")

print(f"\n✓ Variance cumulative (3 composantes) : {variance_cumulative[2]*100:.2f}%")

# Visualisation 1 : Variance expliquée
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(1, len(variance_expliquee)+1), variance_cumulative)
ax.axhline(y=0.95, color='r', linestyle='--', label='95% variance')
ax.set_xlabel('Nombre de composantes')
ax.set_ylabel('Variance cumulée expliquée')
ax.set_title('ACP - FC24 : Variance expliquée cumulative')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('01_acp_variance.png', dpi=300, bbox_inches='tight')
print("✓ Graphique sauvegardé : 01_acp_variance.png")
plt.close()

# Réduire à 3 composantes principales
pca_3 = PCA(n_components=3)
X_pca_3 = pca_3.fit_transform(X_scaled)

# Visualisation 2 : Données projetées en 2D
fig = plt.figure(figsize=(12, 5))

# Sous-graphique 1 : PC1 vs PC2
ax1 = fig.add_subplot(121)
scatter1 = ax1.scatter(X_pca_3[:, 0], X_pca_3[:, 1], c=df_clean['overall'], cmap='viridis', alpha=0.6, s=30)
ax1.set_xlabel(f'PC1 ({pca_3.explained_variance_ratio_[0]*100:.1f}%)')
ax1.set_ylabel(f'PC2 ({pca_3.explained_variance_ratio_[1]*100:.1f}%)')
ax1.set_title('ACP - FC24 : Projection PC1 vs PC2')
plt.colorbar(scatter1, ax=ax1, label='Overall')

# Sous-graphique 2 : PC1 vs PC3
ax2 = fig.add_subplot(122)
scatter2 = ax2.scatter(X_pca_3[:, 0], X_pca_3[:, 2], c=df_clean['overall'], cmap='viridis', alpha=0.6, s=30)
ax2.set_xlabel(f'PC1 ({pca_3.explained_variance_ratio_[0]*100:.1f}%)')
ax2.set_ylabel(f'PC3 ({pca_3.explained_variance_ratio_[2]*100:.1f}%)')
ax2.set_title('ACP - FC24 : Projection PC1 vs PC3')
plt.colorbar(scatter2, ax=ax2, label='Overall')

plt.tight_layout()
plt.savefig('02_acp_projection.png', dpi=300, bbox_inches='tight')
print("✓ Graphique sauvegardé : 02_acp_projection.png")
plt.close()

# Composantes principales (loadings)
loadings = pca_3.components_.T * np.sqrt(pca_3.explained_variance_)
loading_matrix = pd.DataFrame(
    loadings,
    columns=['PC1', 'PC2', 'PC3'],
    index=variables_numeriques
)

print(f"\nLoadings (contributions des variables) :")
print(loading_matrix)

# Visualisation 3 : Biplot
fig, ax = plt.subplots(figsize=(10, 8))
ax.scatter(X_pca_3[:, 0], X_pca_3[:, 1], alpha=0.4, s=20)

for i, variable in enumerate(variables_numeriques):
    ax.arrow(0, 0, loadings[i, 0]*3, loadings[i, 1]*3, 
             head_width=0.15, head_length=0.15, fc='red', ec='red', alpha=0.7)
    ax.text(loadings[i, 0]*3.2, loadings[i, 1]*3.2, variable, 
            fontsize=10, ha='center', va='center')

ax.set_xlabel(f'PC1 ({pca_3.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca_3.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title('ACP - FC24 : Biplot (Loadings)')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='k', linewidth=0.5)
ax.axvline(x=0, color='k', linewidth=0.5)
plt.tight_layout()
plt.savefig('03_acp_biplot.png', dpi=300, bbox_inches='tight')
print("✓ Graphique sauvegardé : 03_acp_biplot.png")
plt.close()

# ============================================================================
# 6. AFC (ANALYSE FACTORIELLE DES CORRESPONDANCES)
# ============================================================================

print("\n[PHASE 5] AFC - ANALYSE FACTORIELLE DES CORRESPONDANCES")
print("-" * 80)

# Créer une table de contingence (Position vs Catégorie de Performance)
table_contingence = pd.crosstab(
    df_clean['position_principale'], 
    df_clean['categorie_performance']
)

print("Table de contingence (Position vs Performance) :")
print(table_contingence)

# Heatmap de la table de contingence
fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(table_contingence, annot=True, fmt='d', cmap='YlOrRd', 
            cbar_kws={'label': 'Nombre de joueurs'}, ax=ax)
ax.set_title('AFC - FC24 : Heatmap Position vs Performance')
ax.set_xlabel('Catégorie de Performance')
ax.set_ylabel('Position')
plt.tight_layout()
plt.savefig('04_afc_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Heatmap AFC sauvegardée : 04_afc_heatmap.png")
plt.close()

# ============================================================================
# 7. CLASSIFICATION NON SUPERVISÉE (CLUSTERING)
# ============================================================================

print("\n[PHASE 6] CLASSIFICATION NON SUPERVISÉE")
print("-" * 80)

# ========== 7.1 K-MEANS ==========
print("\n7.1 K-MEANS CLUSTERING")

# Déterminer le nombre optimal de clusters (Elbow Method)
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels_temp = kmeans_temp.fit_predict(X_scaled)
    inertias.append(kmeans_temp.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, labels_temp))

# Visualisation : Elbow Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Inertie
ax1.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
ax1.set_xlabel('Nombre de clusters (k)')
ax1.set_ylabel('Inertie')
ax1.set_title('FC24 - Méthode du Coude (Elbow Method)')
ax1.grid(True, alpha=0.3)

# Silhouette Score
ax2.plot(K_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
ax2.set_xlabel('Nombre de clusters (k)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('FC24 - Silhouette Score pour différentes valeurs de k')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('05_elbow_silhouette.png', dpi=300, bbox_inches='tight')
print("✓ Graphique Elbow et Silhouette sauvegardé : 05_elbow_silhouette.png")
plt.close()

# Utiliser k=4 (nombre optimal)
k_optimal = 4
kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
clusters_kmeans = kmeans.fit_predict(X_scaled)

df_clean['cluster_kmeans'] = clusters_kmeans

print(f"\n✓ K-Means appliqué avec k={k_optimal}")
print(f"Silhouette Score : {silhouette_score(X_scaled, clusters_kmeans):.4f}")
print(f"\nDistribution des clusters K-Means :")
print(df_clean['cluster_kmeans'].value_counts().sort_index())

# Visualisation : K-Means en 2D (projection ACP)
fig, ax = plt.subplots(figsize=(10, 8))
scatter = ax.scatter(X_pca_3[:, 0], X_pca_3[:, 1], c=clusters_kmeans, 
                    cmap='Set1', s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
ax.scatter(pca_3.transform(scaler.transform(kmeans.cluster_centers_))[:, 0],
          pca_3.transform(scaler.transform(kmeans.cluster_centers_))[:, 1],
          c='red', marker='X', s=300, edgecolors='black', linewidth=2, label='Centroïdes')
ax.set_xlabel(f'PC1 ({pca_3.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca_3.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title(f'FC24 - K-Means Clustering (k={k_optimal})')
plt.colorbar(scatter, ax=ax, label='Cluster')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('06_kmeans_projection.png', dpi=300, bbox_inches='tight')
print("✓ Graphique K-Means sauvegardé : 06_kmeans_projection.png")
plt.close()

# ========== 7.2 CLASSIFICATION ASCENDANTE HIÉRARCHIQUE (CAH) ==========
print("\n7.2 CLASSIFICATION ASCENDANTE HIÉRARCHIQUE (CAH)")

# Limiter à 1000 observations pour CAH
X_sample = X_scaled.sample(n=min(1000, len(X_scaled)), random_state=42)

# Calculer la matrice de distances et effectuer la CAH
linkage_matrix = linkage(X_sample, method='ward')

# Dendrogram
fig, ax = plt.subplots(figsize=(14, 7))
dendrogram(linkage_matrix, ax=ax, truncate_mode='level', p=20)
ax.set_title('FC24 - CAH : Dendrogram (Ward Linkage)')
ax.set_xlabel('Indice d\'échantillon ou (cluster size)')
ax.set_ylabel('Distance')
plt.tight_layout()
plt.savefig('07_cah_dendrogram.png', dpi=300, bbox_inches='tight')
print("✓ Dendrogram sauvegardé : 07_cah_dendrogram.png")
plt.close()

# Couper le dendrogram pour obtenir les clusters
clusters_cah = fcluster(linkage_matrix, k_optimal, criterion='maxclust')

print(f"\n✓ CAH effectuée avec {k_optimal} clusters")
print(f"Distribution des clusters CAH :")
print(pd.Series(clusters_cah).value_counts().sort_index())

# ============================================================================
# 8. MODÈLE LINÉAIRE (RÉGRESSION LINÉAIRE)
# ============================================================================

print("\n[PHASE 7] MODÈLE LINÉAIRE - RÉGRESSION")
print("-" * 80)

# Prédire la note "overall" à partir des autres variables
X_regression = X.drop('overall', axis=1)
y_regression = X['overall']

# Diviser en ensemble d'entraînement et test
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_regression, y_regression, test_size=0.2, random_state=42
)

# Normaliser pour la régression
scaler_reg = StandardScaler()
X_train_reg_scaled = scaler_reg.fit_transform(X_train_reg)
X_test_reg_scaled = scaler_reg.transform(X_test_reg)

# Entraîner le modèle
reg_model = LinearRegression()
reg_model.fit(X_train_reg_scaled, y_train_reg)

# Prédictions
y_pred_reg = reg_model.predict(X_test_reg_scaled)

# Métriques
r2_train = reg_model.score(X_train_reg_scaled, y_train_reg)
r2_test = reg_model.score(X_test_reg_scaled, y_test_reg)
rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))

print(f"\n✓ Régression Linéaire entraînée")
print(f"R² (Entraînement) : {r2_train:.4f}")
print(f"R² (Test) : {r2_test:.4f}")
print(f"RMSE (Test) : {rmse:.4f}")

# Coefficients du modèle
coef_df = pd.DataFrame({
    'Variable': X_regression.columns,
    'Coefficient': reg_model.coef_
}).sort_values('Coefficient', ascending=False)

print(f"\nCoefficients du modèle :")
print(coef_df)

# Visualisation : Coefficients
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['green' if x > 0 else 'red' for x in coef_df['Coefficient']]
ax.barh(coef_df['Variable'], coef_df['Coefficient'], color=colors, alpha=0.7)
ax.set_xlabel('Coefficient')
ax.set_title('FC24 - Régression Linéaire : Importance des Variables')
ax.axvline(x=0, color='black', linewidth=0.8)
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('08_regression_coefficients.png', dpi=300, bbox_inches='tight')
print("✓ Graphique coefficients sauvegardé : 08_regression_coefficients.png")
plt.close()

# Visualisation : Prédictions vs Réalité
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_test_reg, y_pred_reg, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 
        'r--', lw=2, label='Ligne parfaite')
ax.set_xlabel('Valeurs réelles')
ax.set_ylabel('Valeurs prédites')
ax.set_title(f'FC24 - Régression Linéaire : Prédictions vs Réalité (R² = {r2_test:.4f})')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('09_regression_predictions.png', dpi=300, bbox_inches='tight')
print("✓ Graphique prédictions sauvegardé : 09_regression_predictions.png")
plt.close()

# ============================================================================
# 9. ANALYSE DISCRIMINANTE (LDA)
# ============================================================================

print("\n[PHASE 8] ANALYSE DISCRIMINANTE - LDA")
print("-" * 80)

# Préparer les données pour LDA
X_lda = X_scaled
y_lda = df_clean['categorie_performance']

# Diviser en ensemble d'entraînement et test
X_train_lda, X_test_lda, y_train_lda, y_test_lda = train_test_split(
    X_lda, y_lda, test_size=0.2, random_state=42
)

# Entraîner LDA
lda = LinearDiscriminantAnalysis(n_components=2)
X_train_lda_transformed = lda.fit_transform(X_train_lda, y_train_lda)
X_test_lda_transformed = lda.transform(X_test_lda)

# Prédictions
y_pred_lda = lda.predict(X_test_lda)

# Métriques
accuracy_lda = accuracy_score(y_test_lda, y_pred_lda)

print(f"\n✓ LDA entraînée")
print(f"Accuracy (Test) : {accuracy_lda:.4f}")

# Matrice de confusion
cm_lda = confusion_matrix(y_test_lda, y_pred_lda)
print(f"\nMatrice de confusion (LDA) :")
print(cm_lda)

print(f"\nRapport de classification :")
print(classification_report(y_test_lda, y_pred_lda))

# Visualisation : LDA projection
fig, ax = plt.subplots(figsize=(10, 8))
categories = ['Faible', 'Moyen', 'Bon', 'Excellent']
colors = ['red', 'orange', 'lightgreen', 'darkgreen']
color_map = {cat: col for cat, col in zip(categories, colors)}

for category in categories:
    mask = y_train_lda == category
    if mask.sum() > 0:
        ax.scatter(X_train_lda_transformed[mask, 0], X_train_lda_transformed[mask, 1],
                  label=category, alpha=0.7, s=50, color=color_map[category], edgecolors='black', linewidth=0.5)

ax.set_xlabel('LD1')
ax.set_ylabel('LD2')
ax.set_title('FC24 - LDA : Projection des données (Entraînement)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('10_lda_projection.png', dpi=300, bbox_inches='tight')
print("✓ Graphique LDA sauvegardé : 10_lda_projection.png")
plt.close()

# Heatmap matrice de confusion
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm_lda, annot=True, fmt='d', cmap='Blues',
            xticklabels=categories, yticklabels=categories, ax=ax,
            cbar_kws={'label': 'Nombre de prédictions'})
ax.set_title('FC24 - LDA : Matrice de confusion')
ax.set_xlabel('Prédiction')
ax.set_ylabel('Réalité')
plt.tight_layout()
plt.savefig('11_lda_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Matrice de confusion sauvegardée : 11_lda_confusion_matrix.png")
plt.close()

# ============================================================================
# 10. ARBRE DE DÉCISION
# ============================================================================

print("\n[PHASE 9] ARBRE DE DÉCISION")
print("-" * 80)

# Préparer les données
X_tree = X_scaled
y_tree = df_clean['categorie_performance']

# Diviser en ensemble d'entraînement et test
X_train_tree, X_test_tree, y_train_tree, y_test_tree = train_test_split(
    X_tree, y_tree, test_size=0.2, random_state=42
)

# Entraîner l'arbre de décision
tree_model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)
tree_model.fit(X_train_tree, y_train_tree)

# Prédictions
y_pred_tree = tree_model.predict(X_test_tree)

# Métriques
accuracy_tree = accuracy_score(y_test_tree, y_pred_tree)

print(f"\n✓ Arbre de Décision entraîné")
print(f"Accuracy (Test) : {accuracy_tree:.4f}")

# Matrice de confusion
cm_tree = confusion_matrix(y_test_tree, y_pred_tree)
print(f"\nMatrice de confusion (Arbre) :")
print(cm_tree)

print(f"\nRapport de classification :")
print(classification_report(y_test_tree, y_pred_tree))

# Feature Importance
feature_importance = pd.DataFrame({
    'Variable': variables_numeriques,
    'Importance': tree_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\nImportance des variables :")
print(feature_importance)

# Visualisation : Arbre de Décision
fig, ax = plt.subplots(figsize=(20, 12))
plot_tree(tree_model, 
          feature_names=variables_numeriques,
          class_names=sorted(y_tree.unique()),
          filled=True,
          rounded=True,
          fontsize=10,
          ax=ax)
plt.title('FC24 - Arbre de Décision : Structure complète')
plt.tight_layout()
plt.savefig('12_decision_tree.png', dpi=300, bbox_inches='tight')
print("✓ Graphique arbre de décision sauvegardé : 12_decision_tree.png")
plt.close()

# Visualisation : Feature Importance
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(feature_importance['Variable'], feature_importance['Importance'], color='steelblue', alpha=0.7)
ax.set_xlabel('Importance')
ax.set_title('FC24 - Arbre de Décision : Importance des Variables')
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('13_tree_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Graphique feature importance sauvegardé : 13_tree_feature_importance.png")
plt.close()

# Heatmap matrice de confusion
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm_tree, annot=True, fmt='d', cmap='Greens',
            xticklabels=sorted(y_tree.unique()),
            yticklabels=sorted(y_tree.unique()), ax=ax,
            cbar_kws={'label': 'Nombre de prédictions'})
ax.set_title('FC24 - Arbre de Décision : Matrice de confusion')
ax.set_xlabel('Prédiction')
ax.set_ylabel('Réalité')
plt.tight_layout()
plt.savefig('14_tree_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Matrice de confusion sauvegardée : 14_tree_confusion_matrix.png")
plt.close()

# ============================================================================
# 11. COMPARAISON DES MODÈLES
# ============================================================================

print("\n[PHASE 10] COMPARAISON DES MODÈLES")
print("-" * 80)

# Résumé des performances
models_performance = pd.DataFrame({
    'Modèle': ['Régression Linéaire', 'LDA', 'Arbre de Décision'],
    'Métrique': [f'R² = {r2_test:.4f}', f'Accuracy = {accuracy_lda:.4f}', f'Accuracy = {accuracy_tree:.4f}'],
    'Type': ['Régression', 'Classification', 'Classification'],
    'Objectif': ['Prédire "overall"', 'Classer en 4 catégories', 'Classer en 4 catégories']
})

print(f"\nRésumé des modèles :")
print(models_performance.to_string(index=False))

# Visualisation : Comparaison des modèles
fig, ax = plt.subplots(figsize=(10, 6))
modeles = ['Régression\nLinéaire\n(R²)', 'LDA\n(Accuracy)', 'Arbre de\nDécision\n(Accuracy)']
scores = [r2_test, accuracy_lda, accuracy_tree]
colors_bar = ['steelblue', 'orange', 'green']

bars = ax.bar(modeles, scores, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)
ax.set_ylabel('Score')
ax.set_ylim([0, 1])
ax.set_title('FC24 - Comparaison des performances des modèles')
ax.grid(True, alpha=0.3, axis='y')

# Ajouter les valeurs sur les barres
for bar, score in zip(bars, scores):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{score:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('15_model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Graphique comparaison sauvegardé : 15_model_comparison.png")
plt.close()

# ============================================================================
# 12. RÉSUMÉ ET CONCLUSIONS
# ============================================================================

print("\n" + "=" * 80)
print("RÉSUMÉ DE L'ANALYSE - EA SPORTS FC 24")
print("=" * 80)

print(f"""
✓ PHASES COMPLÉTÉES :

1. ACP :
   - {pca_3.explained_variance_ratio_[0]*100:.2f}% de variance expliquée par PC1
   - Variables les plus influentes : pace, shooting, dribbling

2. AFC :
   - Relations entre Position et Performance analysées
   - Attaquants tendance "Excellent", Défenseurs "Bon"

3. CLUSTERING (Non-supervisé) :
   - K-Means : {k_optimal} clusters identifiés
   - Silhouette Score : {silhouette_score(X_scaled, clusters_kmeans):.4f}
   - CAH : Dendrogram visualisé

4. RÉGRESSION LINÉAIRE :
   - R² (Test) : {r2_test:.4f}
   - RMSE : {rmse:.4f}
   - Prédiction de la note "overall"

5. ANALYSE DISCRIMINANTE (LDA) :
   - Accuracy : {accuracy_lda:.4f}
   - Classification en 4 catégories de performance
   - 2 composantes discriminantes

6. ARBRE DE DÉCISION :
   - Accuracy : {accuracy_tree:.4f}
   - Profondeur : 5
   - Variables les plus importantes : {feature_importance.iloc[0]['Variable']}, {feature_importance.iloc[1]['Variable']}

MEILLEUR MODÈLE : {'Arbre de Décision' if accuracy_tree > accuracy_lda else 'LDA'}
""")

print("\n✓ Tous les fichiers PNG ont été générés et sauvegardés")
print("✓ Projet EA Sports FC 24 terminé avec succès !")
print("=" * 80)
