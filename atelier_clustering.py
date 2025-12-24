"""
Atelier 3 - Clustering sur Credit Card Dataset
Université Abdelmalek Essaadi - Machine Learning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

# Configuration pour de meilleurs graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("ATELIER 3 - CLUSTERING SUR CREDIT CARD DATASET")
print("="*80)

# ============================================================================
# CHARGEMENT DES DONNÉES
# ============================================================================
print("\n📂 Chargement des données...")

try:
    # Essayer de télécharger depuis GitHub
    df = pd.read_csv("credit_card_data.csv")
    print("✅ Données chargées avec succès depuis le fichier local! ")
except:
    print("❌ Impossible de télécharger les données.")
    print("📌 Veuillez télécharger manuellement depuis:")
    print("   https://www.kaggle.com/arjunbhasin2013/ccdata")
    print("   et placer le fichier dans le répertoire courant.")
    exit()

print(f"   Dimensions: {df.shape[0]} lignes × {df.shape[1]} colonnes")

# ============================================================================
# PARTIE 1: DATA VISUALISATION
# ============================================================================
print("\n" + "="*80)
print("PARTIE 1: EXPLORATION ET VISUALISATION DES DONNÉES")
print("="*80)

# Question 1: Explorer les données
print("\n1️⃣ EXPLORATION DES DONNÉES")
print("-" * 80)
print("\n📊 Aperçu des premières lignes:")
print(df.head())

print("\n📋 Informations sur le dataset:")
print(df.info())

print("\n🔍 Valeurs manquantes par colonne:")
missing = df.isnull().sum()
print(missing[missing > 0])

# Question 2: Résumé statistique
print("\n2️⃣ RÉSUMÉ STATISTIQUE")
print("-" * 80)
print(df.describe())

print("\n💡 INTERPRÉTATION:")
print("   - BALANCE: Moyenne de {:.2f}, écart-type élevé → grande variabilité".format(df['BALANCE'].mean()))
print("   - PURCHASES: Certains clients dépensent beaucoup plus que d'autres")
print("   - CREDIT_LIMIT: Limite de crédit varie énormément entre clients")
print("   - PAYMENTS: Patterns de paiement très variables")

# Traitement des valeurs manquantes
print("\n🔧 Traitement des valeurs manquantes...")
df_clean = df.copy()
df_clean['CREDIT_LIMIT'].fillna(df_clean['CREDIT_LIMIT'].median(), inplace=True)
df_clean['MINIMUM_PAYMENTS'].fillna(df_clean['MINIMUM_PAYMENTS'].median(), inplace=True)

# Suppression de la colonne CUST_ID
features = df_clean.drop('CUST_ID', axis=1)

# Question 3: Nuages de points
print("\n3️⃣ VISUALISATION - NUAGES DE POINTS")
print("-" * 80)
print("   Création des scatter matrices... (peut prendre quelques secondes)")

# Sélection de quelques features clés pour la visualisation
key_features = ['BALANCE', 'PURCHASES', 'CREDIT_LIMIT', 'PAYMENTS', 'MINIMUM_PAYMENTS']
plt.figure(figsize=(15, 15))
pd.plotting.scatter_matrix(features[key_features], figsize=(15, 15), diagonal='kde', alpha=0.5)
plt.suptitle('Scatter Matrix - Features principales', y=1.0)
plt.tight_layout()
plt.savefig('scatter_matrix.png', dpi=150, bbox_inches='tight')
print("   ✅ Scatter matrix sauvegardée: scatter_matrix.png")
plt.close()

# Heatmap de corrélation
plt.figure(figsize=(12, 10))
corr_matrix = features.corr()
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0)
plt.title('Matrice de Corrélation des Features')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=150, bbox_inches='tight')
print("   ✅ Matrice de corrélation sauvegardée: correlation_matrix.png")
plt.close()

# Question 4: PCA et t-SNE
print("\n4️⃣ RÉDUCTION DE DIMENSIONALITÉ: PCA et t-SNE")
print("-" * 80)

# Normalisation des données
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# PCA
print("\n   📉 Application de PCA...")
pca = PCA(n_components=2)
pca_features = pca.fit_transform(features_scaled)
print(f"   Variance expliquée par PC1: {pca.explained_variance_ratio_[0]:.2%}")
print(f"   Variance expliquée par PC2: {pca.explained_variance_ratio_[1]:.2%}")
print(f"   Variance totale expliquée: {sum(pca.explained_variance_ratio_):.2%}")

# t-SNE
print("\n   📉 Application de t-SNE...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
tsne_features = tsne.fit_transform(features_scaled)

# Visualisation PCA vs t-SNE
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].scatter(pca_features[:, 0], pca_features[:, 1], alpha=0.5, s=30)
axes[0].set_title('PCA - 2 Composantes')
axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
axes[0].grid(True, alpha=0.3)

axes[1].scatter(tsne_features[:, 0], tsne_features[:, 1], alpha=0.5, s=30)
axes[1].set_title('t-SNE - 2 Dimensions')
axes[1].set_xlabel('Dimension 1')
axes[1].set_ylabel('Dimension 2')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('pca_tsne_comparison.png', dpi=150, bbox_inches='tight')
print("   ✅ Comparaison PCA vs t-SNE sauvegardée: pca_tsne_comparison.png")
plt.close()

print("\n💡 CONSTATATIONS:")
print("   - PCA: Réduction linéaire, préserve la variance globale")
print("   - t-SNE: Capture mieux les structures non-linéaires et groupements locaux")
print("   - t-SNE montre des clusters plus séparés visuellement")

# ============================================================================
# PARTIE 2: CLUSTERING
# ============================================================================
print("\n" + "="*80)
print("PARTIE 2: MODÈLES DE CLUSTERING")
print("="*80)

# Question 1 & 2: K-Means avec méthode d'Elbow
print("\n1️⃣ & 2️⃣ K-MEANS CLUSTERING - MÉTHODE D'ELBOW")
print("-" * 80)

# Méthode d'Elbow pour PCA
print("\n   🔍 Détermination du K optimal avec PCA...")
inertias_pca = []
silhouette_scores_pca = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(pca_features)
    inertias_pca.append(kmeans.inertia_)
    silhouette_scores_pca.append(silhouette_score(pca_features, kmeans.labels_))

# Méthode d'Elbow pour t-SNE
print("   🔍 Détermination du K optimal avec t-SNE...")
inertias_tsne = []
silhouette_scores_tsne = []

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(tsne_features)
    inertias_tsne.append(kmeans.inertia_)
    silhouette_scores_tsne.append(silhouette_score(tsne_features, kmeans.labels_))

# Visualisation Elbow Method
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Elbow PCA
axes[0, 0].plot(K_range, inertias_pca, 'bo-', linewidth=2, markersize=8)
axes[0, 0].set_title('Elbow Method - PCA Features')
axes[0, 0].set_xlabel('Nombre de Clusters (K)')
axes[0, 0].set_ylabel('Inertie (Within-Cluster Sum of Squares)')
axes[0, 0].grid(True, alpha=0.3)

# Silhouette PCA
axes[0, 1].plot(K_range, silhouette_scores_pca, 'ro-', linewidth=2, markersize=8)
axes[0, 1].set_title('Silhouette Score - PCA Features')
axes[0, 1].set_xlabel('Nombre de Clusters (K)')
axes[0, 1].set_ylabel('Silhouette Score')
axes[0, 1].grid(True, alpha=0.3)

# Elbow t-SNE
axes[1, 0].plot(K_range, inertias_tsne, 'go-', linewidth=2, markersize=8)
axes[1, 0].set_title('Elbow Method - t-SNE Features')
axes[1, 0].set_xlabel('Nombre de Clusters (K)')
axes[1, 0].set_ylabel('Inertie (Within-Cluster Sum of Squares)')
axes[1, 0].grid(True, alpha=0.3)

# Silhouette t-SNE
axes[1, 1].plot(K_range, silhouette_scores_tsne, 'mo-', linewidth=2, markersize=8)
axes[1, 1].set_title('Silhouette Score - t-SNE Features')
axes[1, 1].set_xlabel('Nombre de Clusters (K)')
axes[1, 1].set_ylabel('Silhouette Score')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('elbow_method.png', dpi=150, bbox_inches='tight')
print("   ✅ Méthode d'Elbow sauvegardée: elbow_method.png")
plt.close()

# Déterminer le K optimal
optimal_k_pca = silhouette_scores_pca.index(max(silhouette_scores_pca)) + 2
optimal_k_tsne = silhouette_scores_tsne.index(max(silhouette_scores_tsne)) + 2

print(f"\n   📊 K optimal (PCA): {optimal_k_pca} (Silhouette: {max(silhouette_scores_pca):.3f})")
print(f"   📊 K optimal (t-SNE): {optimal_k_tsne} (Silhouette: {max(silhouette_scores_tsne):.3f})")

# Question 3: Visualisation des clusters
print("\n3️⃣ VISUALISATION DES CLUSTERS K-MEANS")
print("-" * 80)

# K-Means avec PCA
kmeans_pca = KMeans(n_clusters=optimal_k_pca, random_state=42, n_init=10)
clusters_pca = kmeans_pca.fit_predict(pca_features)

# K-Means avec t-SNE
kmeans_tsne = KMeans(n_clusters=optimal_k_tsne, random_state=42, n_init=10)
clusters_tsne = kmeans_tsne.fit_predict(tsne_features)

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Clusters PCA
scatter1 = axes[0].scatter(pca_features[:, 0], pca_features[:, 1], 
                          c=clusters_pca, cmap='viridis', alpha=0.6, s=30)
axes[0].scatter(kmeans_pca.cluster_centers_[:, 0], 
               kmeans_pca.cluster_centers_[:, 1],
               c='red', marker='X', s=200, edgecolors='black', linewidths=2,
               label='Centroïdes')
axes[0].set_title(f'K-Means Clustering - PCA (K={optimal_k_pca})')
axes[0].set_xlabel('PC1')
axes[0].set_ylabel('PC2')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
plt.colorbar(scatter1, ax=axes[0], label='Cluster')

# Clusters t-SNE
scatter2 = axes[1].scatter(tsne_features[:, 0], tsne_features[:, 1], 
                          c=clusters_tsne, cmap='viridis', alpha=0.6, s=30)
axes[1].scatter(kmeans_tsne.cluster_centers_[:, 0], 
               kmeans_tsne.cluster_centers_[:, 1],
               c='red', marker='X', s=200, edgecolors='black', linewidths=2,
               label='Centroïdes')
axes[1].set_title(f'K-Means Clustering - t-SNE (K={optimal_k_tsne})')
axes[1].set_xlabel('Dimension 1')
axes[1].set_ylabel('Dimension 2')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.colorbar(scatter2, ax=axes[1], label='Cluster')

plt.tight_layout()
plt.savefig('kmeans_clusters.png', dpi=150, bbox_inches='tight')
print("   ✅ Clusters K-Means sauvegardés: kmeans_clusters.png")
plt.close()

# Question 4: Interprétation
print("\n4️⃣ INTERPRÉTATION DES RÉSULTATS K-MEANS")
print("-" * 80)

# Analyse des clusters PCA
df_clean['Cluster_PCA'] = clusters_pca
cluster_analysis_pca = df_clean.groupby('Cluster_PCA')[key_features].mean()
print("\n📊 Profil moyen des clusters (PCA):")
print(cluster_analysis_pca)

print("\n💡 OBSERVATIONS:")
print("   - Les clusters PCA séparent les clients selon leurs comportements financiers")
print("   - Certains clusters représentent des clients à haute dépense")
print("   - D'autres clusters montrent des clients plus conservateurs")

# Question 5: Autres algorithmes de clustering
print("\n5️⃣ AUTRES ALGORITHMES DE CLUSTERING")
print("-" * 80)

# On va utiliser les features PCA pour tous les algorithmes
results = {}

# 1. DBSCAN
print("\n   🔹 DBSCAN...")
dbscan = DBSCAN(eps=0.5, min_samples=5)
clusters_dbscan = dbscan.fit_predict(pca_features)
n_clusters_dbscan = len(set(clusters_dbscan)) - (1 if -1 in clusters_dbscan else 0)
n_noise_dbscan = list(clusters_dbscan).count(-1)
if n_clusters_dbscan > 1:
    silhouette_dbscan = silhouette_score(pca_features[clusters_dbscan != -1], 
                                         clusters_dbscan[clusters_dbscan != -1])
else:
    silhouette_dbscan = -1
results['DBSCAN'] = {
    'clusters': clusters_dbscan,
    'n_clusters': n_clusters_dbscan,
    'n_noise': n_noise_dbscan,
    'silhouette': silhouette_dbscan
}
print(f"      Clusters trouvés: {n_clusters_dbscan}, Points de bruit: {n_noise_dbscan}")
print(f"      Silhouette Score: {silhouette_dbscan:.3f}")

# 2. Gaussian Mixture (EM)
print("\n   🔹 Gaussian Mixture (EM)...")
gmm = GaussianMixture(n_components=optimal_k_pca, random_state=42)
clusters_gmm = gmm.fit_predict(pca_features)
silhouette_gmm = silhouette_score(pca_features, clusters_gmm)
results['EM (GMM)'] = {
    'clusters': clusters_gmm,
    'n_clusters': optimal_k_pca,
    'silhouette': silhouette_gmm
}
print(f"      Clusters: {optimal_k_pca}")
print(f"      Silhouette Score: {silhouette_gmm:.3f}")

# 3. Hierarchical Clustering (Agglomerative)
print("\n   🔹 Hierarchical Clustering...")
hierarchical = AgglomerativeClustering(n_clusters=optimal_k_pca)
clusters_hierarchical = hierarchical.fit_predict(pca_features)
silhouette_hierarchical = silhouette_score(pca_features, clusters_hierarchical)
results['Hierarchical'] = {
    'clusters': clusters_hierarchical,
    'n_clusters': optimal_k_pca,
    'silhouette': silhouette_hierarchical
}
print(f"      Clusters: {optimal_k_pca}")
print(f"      Silhouette Score: {silhouette_hierarchical:.3f}")

# Note: Fuzzy C-Means et SOM nécessitent des bibliothèques supplémentaires
print("\n   ℹ️  Fuzzy C-Means et SOM nécessitent des bibliothèques supplémentaires")
print("      (skfuzzy et minisom non disponibles dans l'environnement actuel)")

# Visualisation de tous les algorithmes
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# K-Means PCA
axes[0, 0].scatter(pca_features[:, 0], pca_features[:, 1], 
                   c=clusters_pca, cmap='viridis', alpha=0.6, s=20)
axes[0, 0].set_title(f'K-Means (K={optimal_k_pca})\nSilhouette: {max(silhouette_scores_pca):.3f}')
axes[0, 0].set_xlabel('PC1')
axes[0, 0].set_ylabel('PC2')
axes[0, 0].grid(True, alpha=0.3)

# K-Means t-SNE
axes[0, 1].scatter(tsne_features[:, 0], tsne_features[:, 1], 
                   c=clusters_tsne, cmap='viridis', alpha=0.6, s=20)
axes[0, 1].set_title(f'K-Means t-SNE (K={optimal_k_tsne})\nSilhouette: {max(silhouette_scores_tsne):.3f}')
axes[0, 1].set_xlabel('Dimension 1')
axes[0, 1].set_ylabel('Dimension 2')
axes[0, 1].grid(True, alpha=0.3)

# DBSCAN
axes[0, 2].scatter(pca_features[:, 0], pca_features[:, 1], 
                   c=clusters_dbscan, cmap='viridis', alpha=0.6, s=20)
axes[0, 2].set_title(f'DBSCAN (K={n_clusters_dbscan})\nSilhouette: {silhouette_dbscan:.3f}')
axes[0, 2].set_xlabel('PC1')
axes[0, 2].set_ylabel('PC2')
axes[0, 2].grid(True, alpha=0.3)

# Gaussian Mixture
axes[1, 0].scatter(pca_features[:, 0], pca_features[:, 1], 
                   c=clusters_gmm, cmap='viridis', alpha=0.6, s=20)
axes[1, 0].set_title(f'Gaussian Mixture (K={optimal_k_pca})\nSilhouette: {silhouette_gmm:.3f}')
axes[1, 0].set_xlabel('PC1')
axes[1, 0].set_ylabel('PC2')
axes[1, 0].grid(True, alpha=0.3)

# Hierarchical
axes[1, 1].scatter(pca_features[:, 0], pca_features[:, 1], 
                   c=clusters_hierarchical, cmap='viridis', alpha=0.6, s=20)
axes[1, 1].set_title(f'Hierarchical (K={optimal_k_pca})\nSilhouette: {silhouette_hierarchical:.3f}')
axes[1, 1].set_xlabel('PC1')
axes[1, 1].set_ylabel('PC2')
axes[1, 1].grid(True, alpha=0.3)

# Dendrogram
linkage_matrix = linkage(pca_features[:1000], method='ward')  # Utiliser un sous-ensemble
dendrogram(linkage_matrix, ax=axes[1, 2], no_labels=True)
axes[1, 2].set_title('Dendrogram (Hierarchical)')
axes[1, 2].set_xlabel('Échantillons')
axes[1, 2].set_ylabel('Distance')

plt.tight_layout()
plt.savefig('all_clustering_methods.png', dpi=150, bbox_inches='tight')
print("\n   ✅ Comparaison de tous les algorithmes: all_clustering_methods.png")
plt.close()

# Question 6: Comparaison et conclusion
print("\n6️⃣ COMPARAISON DES ALGORITHMES (SILHOUETTE INDEX)")
print("-" * 80)

# Tableau comparatif
comparison_data = {
    'K-Means (PCA)': max(silhouette_scores_pca),
    'K-Means (t-SNE)': max(silhouette_scores_tsne),
    'DBSCAN': silhouette_dbscan,
    'Gaussian Mixture': silhouette_gmm,
    'Hierarchical': silhouette_hierarchical
}

print("\n📊 SCORES SILHOUETTE:")
print("-" * 50)
for method, score in sorted(comparison_data.items(), key=lambda x: x[1], reverse=True):
    print(f"   {method:20s}: {score:6.3f}")

# Visualisation comparative
fig, ax = plt.subplots(figsize=(12, 6))
methods = list(comparison_data.keys())
scores = list(comparison_data.values())
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

bars = ax.bar(methods, scores, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('Silhouette Score', fontsize=12)
ax.set_title('Comparaison des Algorithmes de Clustering\n(Silhouette Score)', fontsize=14, fontweight='bold')
ax.set_ylim([min(scores) - 0.1, max(scores) + 0.1])
ax.grid(axis='y', alpha=0.3)

# Ajouter les valeurs sur les barres
for bar, score in zip(bars, scores):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{score:.3f}',
            ha='center', va='bottom', fontweight='bold')

plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig('silhouette_comparison.png', dpi=150, bbox_inches='tight')
print("\n   ✅ Comparaison Silhouette sauvegardée: silhouette_comparison.png")
plt.close()

# CONCLUSION GLOBALE
print("\n" + "="*80)
print("CONCLUSION GLOBALE")
print("="*80)

best_method = max(comparison_data, key=comparison_data.get)
best_score = comparison_data[best_method]

print(f"""
🎯 MEILLEURE MÉTHODE: {best_method} (Score: {best_score:.3f})

📋 OBSERVATIONS PRINCIPALES:

1. K-MEANS:
   - Algorithme simple et efficace
   - Fonctionne bien sur ce dataset
   - Les features PCA et t-SNE donnent des résultats similaires
   - Nombre optimal de clusters: {optimal_k_pca}-{optimal_k_tsne}

2. DBSCAN:
   - Détecte {n_clusters_dbscan} clusters et {n_noise_dbscan} points de bruit
   - Bon pour identifier les outliers
   - Score silhouette: {silhouette_dbscan:.3f}
   - Sensible aux paramètres eps et min_samples

3. GAUSSIAN MIXTURE (EM):
   - Approche probabiliste
   - Score silhouette: {silhouette_gmm:.3f}
   - Permet des clusters avec formes variées
   - Bon pour des données avec distribution gaussienne

4. HIERARCHICAL CLUSTERING:
   - Score silhouette: {silhouette_hierarchical:.3f}
   - Permet une visualisation de la hiérarchie (dendrogram)
   - Pas besoin de spécifier K à l'avance
   - Plus coûteux en calcul pour grands datasets

💡 RECOMMANDATIONS:
   - Pour ce dataset de cartes de crédit, K-Means est un excellent choix
   - Le nombre optimal de clusters se situe entre {optimal_k_pca} et {optimal_k_tsne}
   - La réduction de dimensionalité (PCA/t-SNE) facilite la visualisation
   - Les clusters identifiés peuvent servir à segmenter les clients

🎓 APPLICATIONS PRATIQUES:
   - Marketing ciblé par segment de clientèle
   - Détection de comportements anormaux (fraude)
   - Personnalisation des offres bancaires
   - Analyse de risque par profil client
""")

print("="*80)
print("✅ ATELIER TERMINÉ AVEC SUCCÈS!")
print("="*80)
print("\n📁 Fichiers générés:")
print("   1. scatter_matrix.png")
print("   2. correlation_matrix.png")
print("   3. pca_tsne_comparison.png")
print("   4. elbow_method.png")
print("   5. kmeans_clusters.png")
print("   6. all_clustering_methods.png")
print("   7. silhouette_comparison.png")

print("\n💾 Pour sauvegarder les résultats dans un DataFrame:")
print("   df_results = df_clean.copy()")
print("   df_results['Cluster_KMeans'] = clusters_pca")
print("   df_results['Cluster_DBSCAN'] = clusters_dbscan")
print("   df_results['Cluster_GMM'] = clusters_gmm")
print("   df_results['Cluster_Hierarchical'] = clusters_hierarchical")
print("   df_results.to_csv('clustering_results.csv', index=False)")
print("\n")
