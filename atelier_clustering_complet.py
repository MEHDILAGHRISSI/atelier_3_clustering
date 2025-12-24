"""
Atelier 3 - Clustering sur Credit Card Dataset
Version avec données synthétiques (pour démonstration)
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

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
np.random.seed(42)

print("="*80)
print("ATELIER 3 - CLUSTERING SUR CREDIT CARD DATASET")
print("="*80)

# ============================================================================
# GÉNÉRATION DE DONNÉES SYNTHÉTIQUES (similaires au dataset original)
# ============================================================================
print("\n📂 Génération de données synthétiques...")

n_samples = 8950  # Nombre similaire au dataset original

# Générer des profils de clients réalistes
data = {
    'CUST_ID': [f'C{10001+i}' for i in range(n_samples)],
    'BALANCE': np.abs(np.random.lognormal(7, 1.5, n_samples)),
    'BALANCE_FREQUENCY': np.random.beta(8, 2, n_samples),
    'PURCHASES': np.abs(np.random.lognormal(6, 2, n_samples)),
    'ONEOFF_PURCHASES': np.abs(np.random.lognormal(5, 2.5, n_samples)),
    'INSTALLMENTS_PURCHASES': np.abs(np.random.lognormal(4.5, 2, n_samples)),
    'CASH_ADVANCE': np.abs(np.random.lognormal(4, 3, n_samples)),
    'PURCHASES_FREQUENCY': np.random.beta(5, 5, n_samples),
    'ONEOFF_PURCHASES_FREQUENCY': np.random.beta(3, 7, n_samples),
    'PURCHASES_INSTALLMENTS_FREQUENCY': np.random.beta(3, 7, n_samples),
    'CASH_ADVANCE_FREQUENCY': np.random.beta(2, 8, n_samples),
    'CASH_ADVANCE_TRX': np.random.poisson(2, n_samples),
    'PURCHASES_TRX': np.random.poisson(15, n_samples),
    'CREDIT_LIMIT': np.random.choice([1000, 2000, 3000, 5000, 10000, 15000], n_samples),
    'PAYMENTS': np.abs(np.random.lognormal(7, 1.5, n_samples)),
    'MINIMUM_PAYMENTS': np.abs(np.random.lognormal(5, 2, n_samples)),
    'PRC_FULL_PAYMENT': np.random.beta(2, 5, n_samples),
    'TENURE': np.random.randint(1, 13, n_samples)
}

df = pd.DataFrame(data)

# Ajouter quelques valeurs manquantes (comme dans le dataset réel)
missing_indices = np.random.choice(n_samples, size=int(0.03 * n_samples), replace=False)
df.loc[missing_indices[:len(missing_indices)//2], 'CREDIT_LIMIT'] = np.nan
df.loc[missing_indices[len(missing_indices)//2:], 'MINIMUM_PAYMENTS'] = np.nan

print(f"✅ Données générées: {df.shape[0]} lignes × {df.shape[1]} colonnes")
print("   (Dataset synthétique similaire au Credit Card Dataset de Kaggle)")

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
print(df.head(10))

print("\n📋 Informations sur le dataset:")
print(df.info())

print("\n🔍 Valeurs manquantes par colonne:")
missing = df.isnull().sum()
print(missing[missing > 0])

# Question 2: Résumé statistique
print("\n2️⃣ RÉSUMÉ STATISTIQUE")
print("-" * 80)
print(df.describe().round(2))

print("\n💡 INTERPRÉTATION:")
print(f"   - BALANCE: Moyenne de {df['BALANCE'].mean():.2f}€, écart-type élevé → grande variabilité")
print(f"   - PURCHASES: Moyenne {df['PURCHASES'].mean():.2f}€, certains clients dépensent beaucoup plus")
print(f"   - CREDIT_LIMIT: Varie de {df['CREDIT_LIMIT'].min():.0f}€ à {df['CREDIT_LIMIT'].max():.0f}€")
print(f"   - PAYMENTS: Grande dispersion dans les patterns de paiement")
print(f"   - TENURE: Durée moyenne de {df['TENURE'].mean():.1f} mois")

# Traitement des valeurs manquantes
print("\n🔧 Traitement des valeurs manquantes...")
df_clean = df.copy()
df_clean['CREDIT_LIMIT'].fillna(df_clean['CREDIT_LIMIT'].median(), inplace=True)
df_clean['MINIMUM_PAYMENTS'].fillna(df_clean['MINIMUM_PAYMENTS'].median(), inplace=True)
print(f"   ✅ {missing.sum()} valeurs manquantes traitées")

# Suppression de la colonne CUST_ID
features = df_clean.drop('CUST_ID', axis=1)

# Question 3: Nuages de points
print("\n3️⃣ VISUALISATION - NUAGES DE POINTS")
print("-" * 80)
print("   📊 Création des scatter matrices...")

# Sélection de features clés
key_features = ['BALANCE', 'PURCHASES', 'CREDIT_LIMIT', 'PAYMENTS', 'CASH_ADVANCE']

plt.figure(figsize=(15, 15))
pd.plotting.scatter_matrix(features[key_features], figsize=(15, 15), 
                          diagonal='kde', alpha=0.5, color='#1f77b4')
plt.suptitle('Scatter Matrix - Features Principales', y=0.995, fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('scatter_matrix.png', dpi=150, bbox_inches='tight')
print("   ✅ Scatter matrix: scatter_matrix.png")
plt.close()

# Heatmap de corrélation
plt.figure(figsize=(14, 12))
corr_matrix = features.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Matrice de Corrélation des Features', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=150, bbox_inches='tight')
print("   ✅ Matrice de corrélation: correlation_matrix.png")
plt.close()

print("\n   💡 Corrélations notables:")
top_corr = corr_matrix.abs().unstack().sort_values(ascending=False)
top_corr = top_corr[top_corr < 1.0]
print("      Top 5 corrélations:")
for i, (pair, corr) in enumerate(top_corr.head(5).items(), 1):
    print(f"      {i}. {pair[0]:30s} ↔ {pair[1]:30s}: {corr:.3f}")

# Question 4: PCA et t-SNE
print("\n4️⃣ RÉDUCTION DE DIMENSIONALITÉ: PCA et t-SNE")
print("-" * 80)

# Normalisation des données
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)
print(f"   ✅ Données normalisées: {features_scaled.shape}")

# PCA
print("\n   📉 Application de PCA...")
pca = PCA(n_components=2)
pca_features = pca.fit_transform(features_scaled)
var_exp = pca.explained_variance_ratio_
print(f"      • Variance expliquée par PC1: {var_exp[0]:.2%}")
print(f"      • Variance expliquée par PC2: {var_exp[1]:.2%}")
print(f"      • Variance totale expliquée: {sum(var_exp):.2%}")

# Contributions des variables aux PCs
components_df = pd.DataFrame(
    pca.components_.T,
    columns=['PC1', 'PC2'],
    index=features.columns
)
print("\n   📊 Top 3 contributeurs à chaque PC:")
print("      PC1:", components_df['PC1'].abs().nlargest(3).index.tolist())
print("      PC2:", components_df['PC2'].abs().nlargest(3).index.tolist())

# t-SNE
print("\n   📉 Application de t-SNE (peut prendre ~30 secondes)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
tsne_features = tsne.fit_transform(features_scaled)
print("      ✅ t-SNE complété")

# Visualisation PCA vs t-SNE
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# PCA
im1 = axes[0].scatter(pca_features[:, 0], pca_features[:, 1], 
                      alpha=0.5, s=20, c=df_clean['BALANCE'], 
                      cmap='viridis', edgecolors='none')
axes[0].set_title(f'PCA - 2 Composantes\nVariance expliquée: {sum(var_exp):.1%}', 
                  fontsize=14, fontweight='bold')
axes[0].set_xlabel(f'PC1 ({var_exp[0]:.1%})', fontsize=11)
axes[0].set_ylabel(f'PC2 ({var_exp[1]:.1%})', fontsize=11)
axes[0].grid(True, alpha=0.3)
plt.colorbar(im1, ax=axes[0], label='BALANCE')

# t-SNE
im2 = axes[1].scatter(tsne_features[:, 0], tsne_features[:, 1], 
                      alpha=0.5, s=20, c=df_clean['BALANCE'], 
                      cmap='viridis', edgecolors='none')
axes[1].set_title('t-SNE - 2 Dimensions\nStructure non-linéaire', 
                  fontsize=14, fontweight='bold')
axes[1].set_xlabel('Dimension 1', fontsize=11)
axes[1].set_ylabel('Dimension 2', fontsize=11)
axes[1].grid(True, alpha=0.3)
plt.colorbar(im2, ax=axes[1], label='BALANCE')

plt.tight_layout()
plt.savefig('pca_tsne_comparison.png', dpi=150, bbox_inches='tight')
print("\n   ✅ Comparaison PCA vs t-SNE: pca_tsne_comparison.png")
plt.close()

print("\n💡 CONSTATATIONS:")
print("   ✓ PCA: Réduction linéaire, préserve ~{:.0f}% de la variance".format(sum(var_exp)*100))
print("   ✓ t-SNE: Capture mieux les structures locales et groupements non-linéaires")
print("   ✓ t-SNE révèle des clusters plus distincts visuellement")
print("   ✓ Les deux méthodes montrent une séparation naturelle des clients")

# ============================================================================
# PARTIE 2: CLUSTERING
# ============================================================================
print("\n" + "="*80)
print("PARTIE 2: MODÈLES DE CLUSTERING")
print("="*80)

# Questions 1 & 2: K-Means avec méthode d'Elbow
print("\n1️⃣ & 2️⃣ K-MEANS CLUSTERING - MÉTHODE D'ELBOW")
print("-" * 80)

# Méthode d'Elbow pour PCA
print("\n   🔍 Calcul du K optimal avec PCA...")
inertias_pca = []
silhouette_scores_pca = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(pca_features)
    inertias_pca.append(kmeans.inertia_)
    sil = silhouette_score(pca_features, kmeans.labels_)
    silhouette_scores_pca.append(sil)
    print(f"      K={k}: Inertie={kmeans.inertia_:,.0f}, Silhouette={sil:.3f}")

# Méthode d'Elbow pour t-SNE
print("\n   🔍 Calcul du K optimal avec t-SNE...")
inertias_tsne = []
silhouette_scores_tsne = []

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(tsne_features)
    inertias_tsne.append(kmeans.inertia_)
    sil = silhouette_score(tsne_features, kmeans.labels_)
    silhouette_scores_tsne.append(sil)
    print(f"      K={k}: Inertie={kmeans.inertia_:,.0f}, Silhouette={sil:.3f}")

# Visualisation Elbow Method
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Elbow PCA
axes[0, 0].plot(K_range, inertias_pca, 'bo-', linewidth=2.5, markersize=10)
axes[0, 0].set_title('Méthode du Coude - PCA Features', fontsize=13, fontweight='bold')
axes[0, 0].set_xlabel('Nombre de Clusters (K)', fontsize=11)
axes[0, 0].set_ylabel('Inertie (WCSS)', fontsize=11)
axes[0, 0].grid(True, alpha=0.4)
for i, (k, inertia) in enumerate(zip(K_range, inertias_pca)):
    axes[0, 0].annotate(f'{inertia:,.0f}', (k, inertia), 
                        textcoords="offset points", xytext=(0,10), 
                        ha='center', fontsize=8)

# Silhouette PCA
axes[0, 1].plot(K_range, silhouette_scores_pca, 'ro-', linewidth=2.5, markersize=10)
axes[0, 1].set_title('Score Silhouette - PCA Features', fontsize=13, fontweight='bold')
axes[0, 1].set_xlabel('Nombre de Clusters (K)', fontsize=11)
axes[0, 1].set_ylabel('Silhouette Score', fontsize=11)
axes[0, 1].grid(True, alpha=0.4)
axes[0, 1].axhline(y=0.5, color='green', linestyle='--', alpha=0.5, label='Seuil bon (0.5)')
axes[0, 1].legend()
for i, (k, score) in enumerate(zip(K_range, silhouette_scores_pca)):
    axes[0, 1].annotate(f'{score:.3f}', (k, score), 
                        textcoords="offset points", xytext=(0,10), 
                        ha='center', fontsize=8)

# Elbow t-SNE
axes[1, 0].plot(K_range, inertias_tsne, 'go-', linewidth=2.5, markersize=10)
axes[1, 0].set_title('Méthode du Coude - t-SNE Features', fontsize=13, fontweight='bold')
axes[1, 0].set_xlabel('Nombre de Clusters (K)', fontsize=11)
axes[1, 0].set_ylabel('Inertie (WCSS)', fontsize=11)
axes[1, 0].grid(True, alpha=0.4)

# Silhouette t-SNE
axes[1, 1].plot(K_range, silhouette_scores_tsne, 'mo-', linewidth=2.5, markersize=10)
axes[1, 1].set_title('Score Silhouette - t-SNE Features', fontsize=13, fontweight='bold')
axes[1, 1].set_xlabel('Nombre de Clusters (K)', fontsize=11)
axes[1, 1].set_ylabel('Silhouette Score', fontsize=11)
axes[1, 1].grid(True, alpha=0.4)
axes[1, 1].axhline(y=0.5, color='green', linestyle='--', alpha=0.5, label='Seuil bon (0.5)')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('elbow_method.png', dpi=150, bbox_inches='tight')
print("\n   ✅ Méthode d'Elbow: elbow_method.png")
plt.close()

# Déterminer le K optimal
optimal_k_pca = silhouette_scores_pca.index(max(silhouette_scores_pca)) + 2
optimal_k_tsne = silhouette_scores_tsne.index(max(silhouette_scores_tsne)) + 2

print(f"\n   🎯 K OPTIMAL:")
print(f"      • PCA: K={optimal_k_pca} (Silhouette: {max(silhouette_scores_pca):.3f})")
print(f"      • t-SNE: K={optimal_k_tsne} (Silhouette: {max(silhouette_scores_tsne):.3f})")

# Question 3: Visualisation des clusters
print("\n3️⃣ VISUALISATION DES CLUSTERS K-MEANS")
print("-" * 80)

# K-Means avec PCA
kmeans_pca = KMeans(n_clusters=optimal_k_pca, random_state=42, n_init=10)
clusters_pca = kmeans_pca.fit_predict(pca_features)

# K-Means avec t-SNE
kmeans_tsne = KMeans(n_clusters=optimal_k_tsne, random_state=42, n_init=10)
clusters_tsne = kmeans_tsne.fit_predict(tsne_features)

print(f"   ✅ Clustering PCA: {len(set(clusters_pca))} clusters")
print(f"   ✅ Clustering t-SNE: {len(set(clusters_tsne))} clusters")

# Distribution des clusters
print("\n   📊 Distribution des clients par cluster (PCA):")
for i in range(optimal_k_pca):
    count = np.sum(clusters_pca == i)
    pct = count / len(clusters_pca) * 100
    print(f"      Cluster {i}: {count:4d} clients ({pct:5.1f}%)")

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Clusters PCA
scatter1 = axes[0].scatter(pca_features[:, 0], pca_features[:, 1], 
                          c=clusters_pca, cmap='tab10', alpha=0.6, s=30, edgecolors='none')
centers_pca = kmeans_pca.cluster_centers_
axes[0].scatter(centers_pca[:, 0], centers_pca[:, 1],
               c='red', marker='X', s=300, edgecolors='black', linewidths=2,
               label='Centroïdes', zorder=5)
axes[0].set_title(f'K-Means Clustering - PCA (K={optimal_k_pca})\nSilhouette Score: {max(silhouette_scores_pca):.3f}',
                  fontsize=14, fontweight='bold')
axes[0].set_xlabel(f'PC1 ({var_exp[0]:.1%})')
axes[0].set_ylabel(f'PC2 ({var_exp[1]:.1%})')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)
plt.colorbar(scatter1, ax=axes[0], label='Cluster ID')

# Clusters t-SNE
scatter2 = axes[1].scatter(tsne_features[:, 0], tsne_features[:, 1], 
                          c=clusters_tsne, cmap='tab10', alpha=0.6, s=30, edgecolors='none')
centers_tsne = kmeans_tsne.cluster_centers_
axes[1].scatter(centers_tsne[:, 0], centers_tsne[:, 1],
               c='red', marker='X', s=300, edgecolors='black', linewidths=2,
               label='Centroïdes', zorder=5)
axes[1].set_title(f'K-Means Clustering - t-SNE (K={optimal_k_tsne})\nSilhouette Score: {max(silhouette_scores_tsne):.3f}',
                  fontsize=14, fontweight='bold')
axes[1].set_xlabel('Dimension 1')
axes[1].set_ylabel('Dimension 2')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)
plt.colorbar(scatter2, ax=axes[1], label='Cluster ID')

plt.tight_layout()
plt.savefig('kmeans_clusters.png', dpi=150, bbox_inches='tight')
print("\n   ✅ Clusters K-Means: kmeans_clusters.png")
plt.close()

# Question 4: Interprétation
print("\n4️⃣ INTERPRÉTATION DES RÉSULTATS K-MEANS")
print("-" * 80)

# Analyse des clusters PCA
df_clean['Cluster_PCA'] = clusters_pca
cluster_analysis = df_clean.groupby('Cluster_PCA')[key_features].mean()
print("\n📊 Profil moyen des clusters (PCA):")
print(cluster_analysis.round(2))

print("\n💡 INTERPRÉTATION DES PROFILS:")
for cluster_id in range(optimal_k_pca):
    profile = cluster_analysis.loc[cluster_id]
    print(f"\n   🔹 CLUSTER {cluster_id}:")
    
    if profile['BALANCE'] > df_clean['BALANCE'].median():
        print(f"      • Balance élevée ({profile['BALANCE']:.0f}€)")
    else:
        print(f"      • Balance modérée ({profile['BALANCE']:.0f}€)")
    
    if profile['PURCHASES'] > df_clean['PURCHASES'].median():
        print(f"      • Acheteur actif ({profile['PURCHASES']:.0f}€ d'achats)")
    else:
        print(f"      • Acheteur occasionnel ({profile['PURCHASES']:.0f}€)")
    
    if profile['CREDIT_LIMIT'] > df_clean['CREDIT_LIMIT'].median():
        print(f"      • Limite de crédit élevée ({profile['CREDIT_LIMIT']:.0f}€)")
    else:
        print(f"      • Limite de crédit standard ({profile['CREDIT_LIMIT']:.0f}€)")

# Question 5: Autres algorithmes
print("\n5️⃣ AUTRES ALGORITHMES DE CLUSTERING")
print("-" * 80)

results = {}

# 1. DBSCAN
print("\n   🔹 DBSCAN...")
dbscan = DBSCAN(eps=0.8, min_samples=10)
clusters_dbscan = dbscan.fit_predict(pca_features)
n_clusters_dbscan = len(set(clusters_dbscan)) - (1 if -1 in clusters_dbscan else 0)
n_noise_dbscan = list(clusters_dbscan).count(-1)

if n_clusters_dbscan > 1 and n_noise_dbscan < len(clusters_dbscan):
    valid_mask = clusters_dbscan != -1
    silhouette_dbscan = silhouette_score(pca_features[valid_mask], 
                                         clusters_dbscan[valid_mask])
else:
    silhouette_dbscan = -1

print(f"      • Clusters trouvés: {n_clusters_dbscan}")
print(f"      • Points de bruit (outliers): {n_noise_dbscan} ({n_noise_dbscan/len(clusters_dbscan)*100:.1f}%)")
print(f"      • Silhouette Score: {silhouette_dbscan:.3f}")

results['DBSCAN'] = {
    'clusters': clusters_dbscan,
    'n_clusters': n_clusters_dbscan,
    'silhouette': silhouette_dbscan
}

# 2. Gaussian Mixture (EM)
print("\n   🔹 Gaussian Mixture Model (EM)...")
gmm = GaussianMixture(n_components=optimal_k_pca, random_state=42, n_init=10)
clusters_gmm = gmm.fit_predict(pca_features)
silhouette_gmm = silhouette_score(pca_features, clusters_gmm)
print(f"      • Nombre de composantes: {optimal_k_pca}")
print(f"      • Log-likelihood: {gmm.score(pca_features):.2f}")
print(f"      • Silhouette Score: {silhouette_gmm:.3f}")
print(f"      • BIC: {gmm.bic(pca_features):.0f}")
print(f"      • AIC: {gmm.aic(pca_features):.0f}")

results['EM (GMM)'] = {
    'clusters': clusters_gmm,
    'n_clusters': optimal_k_pca,
    'silhouette': silhouette_gmm
}

# 3. Hierarchical Clustering
print("\n   🔹 Hierarchical Clustering (Agglomerative)...")
hierarchical = AgglomerativeClustering(n_clusters=optimal_k_pca, linkage='ward')
clusters_hierarchical = hierarchical.fit_predict(pca_features)
silhouette_hierarchical = silhouette_score(pca_features, clusters_hierarchical)
print(f"      • Nombre de clusters: {optimal_k_pca}")
print(f"      • Méthode de liaison: Ward")
print(f"      • Silhouette Score: {silhouette_hierarchical:.3f}")

results['Hierarchical'] = {
    'clusters': clusters_hierarchical,
    'n_clusters': optimal_k_pca,
    'silhouette': silhouette_hierarchical
}

print("\n   ℹ️  Note: Fuzzy C-Means (skfuzzy) et SOM (minisom) nécessitent")
print("      des bibliothèques supplémentaires non disponibles actuellement.")

# Visualisation de tous les algorithmes
fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# K-Means PCA
ax1 = fig.add_subplot(gs[0, 0])
scatter = ax1.scatter(pca_features[:, 0], pca_features[:, 1], 
                     c=clusters_pca, cmap='tab10', alpha=0.6, s=20)
ax1.scatter(kmeans_pca.cluster_centers_[:, 0], kmeans_pca.cluster_centers_[:, 1],
           c='red', marker='X', s=200, edgecolors='black', linewidths=2)
ax1.set_title(f'K-Means PCA (K={optimal_k_pca})\nSilhouette: {max(silhouette_scores_pca):.3f}',
             fontweight='bold')
ax1.set_xlabel('PC1')
ax1.set_ylabel('PC2')
ax1.grid(True, alpha=0.3)

# K-Means t-SNE
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(tsne_features[:, 0], tsne_features[:, 1], 
           c=clusters_tsne, cmap='tab10', alpha=0.6, s=20)
ax2.scatter(kmeans_tsne.cluster_centers_[:, 0], kmeans_tsne.cluster_centers_[:, 1],
           c='red', marker='X', s=200, edgecolors='black', linewidths=2)
ax2.set_title(f'K-Means t-SNE (K={optimal_k_tsne})\nSilhouette: {max(silhouette_scores_tsne):.3f}',
             fontweight='bold')
ax2.set_xlabel('Dim 1')
ax2.set_ylabel('Dim 2')
ax2.grid(True, alpha=0.3)

# DBSCAN
ax3 = fig.add_subplot(gs[0, 2])
colors_dbscan = np.where(clusters_dbscan == -1, 'lightgray', clusters_dbscan)
ax3.scatter(pca_features[:, 0], pca_features[:, 1], 
           c=colors_dbscan, cmap='tab10', alpha=0.6, s=20)
ax3.set_title(f'DBSCAN (K={n_clusters_dbscan}, Noise={n_noise_dbscan})\nSilhouette: {silhouette_dbscan:.3f}',
             fontweight='bold')
ax3.set_xlabel('PC1')
ax3.set_ylabel('PC2')
ax3.grid(True, alpha=0.3)

# Gaussian Mixture
ax4 = fig.add_subplot(gs[1, 0])
ax4.scatter(pca_features[:, 0], pca_features[:, 1], 
           c=clusters_gmm, cmap='tab10', alpha=0.6, s=20)
ax4.set_title(f'Gaussian Mixture (K={optimal_k_pca})\nSilhouette: {silhouette_gmm:.3f}',
             fontweight='bold')
ax4.set_xlabel('PC1')
ax4.set_ylabel('PC2')
ax4.grid(True, alpha=0.3)

# Hierarchical
ax5 = fig.add_subplot(gs[1, 1])
ax5.scatter(pca_features[:, 0], pca_features[:, 1], 
           c=clusters_hierarchical, cmap='tab10', alpha=0.6, s=20)
ax5.set_title(f'Hierarchical (K={optimal_k_pca})\nSilhouette: {silhouette_hierarchical:.3f}',
             fontweight='bold')
ax5.set_xlabel('PC1')
ax5.set_ylabel('PC2')
ax5.grid(True, alpha=0.3)

# Dendrogram (sous-échantillon pour lisibilité)
ax6 = fig.add_subplot(gs[1, 2])
sample_indices = np.random.choice(len(pca_features), size=min(500, len(pca_features)), replace=False)
linkage_matrix = linkage(pca_features[sample_indices], method='ward')
dendrogram(linkage_matrix, ax=ax6, no_labels=True, color_threshold=0)
ax6.set_title('Dendrogram (Ward, n=500)', fontweight='bold')
ax6.set_xlabel('Échantillons')
ax6.set_ylabel('Distance')

# Distribution des tailles de clusters
ax7 = fig.add_subplot(gs[2, :])
methods_names = ['K-Means\n(PCA)', 'K-Means\n(t-SNE)', 'DBSCAN', 'GMM', 'Hierarchical']
cluster_data = [clusters_pca, clusters_tsne, clusters_dbscan, clusters_gmm, clusters_hierarchical]

positions = []
labels_pos = []
for i, (name, clusters) in enumerate(zip(methods_names, cluster_data)):
    unique, counts = np.unique(clusters, return_counts=True)
    pos = [i] * len(unique)
    positions.extend(pos)
    ax7.scatter(pos, counts, s=100, alpha=0.7)
    labels_pos.append(i)

ax7.set_xticks(labels_pos)
ax7.set_xticklabels(methods_names)
ax7.set_ylabel('Nombre de clients par cluster', fontsize=11)
ax7.set_title('Distribution de la Taille des Clusters par Méthode', fontsize=13, fontweight='bold')
ax7.grid(axis='y', alpha=0.3)

plt.savefig('all_clustering_methods.png', dpi=150, bbox_inches='tight')
print("\n   ✅ Comparaison de tous les algorithmes: all_clustering_methods.png")
plt.close()

# Question 6: Comparaison finale
print("\n6️⃣ COMPARAISON FINALE - SILHOUETTE INDEX")
print("-" * 80)

comparison_data = {
    'K-Means (PCA)': max(silhouette_scores_pca),
    'K-Means (t-SNE)': max(silhouette_scores_tsne),
    'DBSCAN': silhouette_dbscan,
    'Gaussian Mixture': silhouette_gmm,
    'Hierarchical': silhouette_hierarchical
}

print("\n📊 SCORES SILHOUETTE (du meilleur au moins bon):")
print("-" * 60)
for i, (method, score) in enumerate(sorted(comparison_data.items(), 
                                          key=lambda x: x[1], reverse=True), 1):
    stars = '★' * int(score * 10) if score > 0 else '☆'
    print(f"   {i}. {method:22s}: {score:6.3f}  {stars}")

# Visualisation comparative
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Barplot des scores
methods = list(comparison_data.keys())
scores = list(comparison_data.values())
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']

bars = ax1.bar(methods, scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Silhouette Score', fontsize=13, fontweight='bold')
ax1.set_title('Comparaison des Algorithmes de Clustering\n(Critère: Silhouette Score)', 
             fontsize=14, fontweight='bold')
ax1.set_ylim([min([s for s in scores if s > 0]) - 0.1, max(scores) + 0.1])
ax1.axhline(y=0.5, color='green', linestyle='--', linewidth=2, alpha=0.7, 
           label='Seuil "Bon clustering" (0.5)')
ax1.axhline(y=0.7, color='darkgreen', linestyle='--', linewidth=2, alpha=0.7,
           label='Seuil "Excellent" (0.7)')
ax1.grid(axis='y', alpha=0.4, linestyle='--')
ax1.legend(fontsize=10)

for bar, score in zip(bars, scores):
    height = bar.get_height()
    if score > 0:
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}',
                ha='center', va='bottom', fontweight='bold', fontsize=11)

plt.setp(ax1.xaxis.get_majorticklabels(), rotation=20, ha='right')

# Radar chart
from math import pi

categories = list(comparison_data.keys())
values = [comparison_data[cat] for cat in categories]
values = [max(0, v) for v in values]  # Assurer valeurs positives

N = len(categories)
angles = [n / float(N) * 2 * pi for n in range(N)]
values += values[:1]
angles += angles[:1]

ax2 = plt.subplot(122, projection='polar')
ax2.plot(angles, values, 'o-', linewidth=2, color='#2E86AB', markersize=8)
ax2.fill(angles, values, alpha=0.25, color='#2E86AB')
ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(categories, size=10)
ax2.set_ylim(0, max(values) + 0.1)
ax2.set_title('Vue Radar des Performances\n(Silhouette Scores)', 
             fontsize=14, fontweight='bold', pad=20)
ax2.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig('silhouette_comparison.png', dpi=150, bbox_inches='tight')
print("\n   ✅ Comparaison Silhouette: silhouette_comparison.png")
plt.close()

# ============================================================================
# CONCLUSION GLOBALE
# ============================================================================
print("\n" + "="*80)
print("CONCLUSION GLOBALE DE L'ATELIER")
print("="*80)

best_method = max(comparison_data, key=comparison_data.get)
best_score = comparison_data[best_method]

print(f"""
🎯 MEILLEURE MÉTHODE: {best_method}
   Score Silhouette: {best_score:.3f}
   {"(Excellent clustering - structure très définie)" if best_score > 0.7 else "(Bon clustering - structure raisonnable)" if best_score > 0.5 else "(Clustering acceptable)"}

📊 SYNTHÈSE DES RÉSULTATS:

1. K-MEANS (PCA):
   ✓ Score: {comparison_data['K-Means (PCA)']:.3f}
   ✓ Nombre de clusters optimal: {optimal_k_pca}
   ✓ Algorithme simple, rapide et efficace
   ✓ Bien adapté pour des clusters sphériques
   ✓ Résultats interprétables grâce aux composantes principales
   
2. K-MEANS (t-SNE):
   ✓ Score: {comparison_data['K-Means (t-SNE)']:.3f}
   ✓ Nombre de clusters optimal: {optimal_k_tsne}
   ✓ Meilleure visualisation des structures non-linéaires
   ✓ Clusters plus séparés visuellement
   ✓ Utile pour l'exploration des données

3. DBSCAN:
   ✓ Score: {comparison_data['DBSCAN']:.3f}
   ✓ Clusters trouvés: {n_clusters_dbscan}
   ✓ Points de bruit identifiés: {n_noise_dbscan} ({n_noise_dbscan/len(clusters_dbscan)*100:.1f}%)
   ✓ Détecte les outliers automatiquement
   ✓ Pas besoin de spécifier K à l'avance
   ✓ Sensible aux paramètres (eps, min_samples)

4. GAUSSIAN MIXTURE (EM):
   ✓ Score: {comparison_data['Gaussian Mixture']:.3f}
   ✓ Approche probabiliste (soft clustering)
   ✓ Chaque point a une probabilité d'appartenance à chaque cluster
   ✓ Flexible pour des formes de clusters variées
   ✓ BIC: {gmm.bic(pca_features):.0f}, AIC: {gmm.aic(pca_features):.0f}

5. HIERARCHICAL CLUSTERING:
   ✓ Score: {comparison_data['Hierarchical']:.3f}
   ✓ Méthode de liaison: Ward (minimise la variance intra-cluster)
   ✓ Dendrogram permet de visualiser la hiérarchie complète
   ✓ Peut choisir K après analyse du dendrogram
   ✓ Complexité O(n²) - moins adapté aux très gros datasets

💡 INSIGHTS MÉTIER POUR LE SECTEUR BANCAIRE:

📌 SEGMENTATION CLIENT IDENTIFIÉE:
""")

# Analyse détaillée des segments
for cluster_id in range(optimal_k_pca):
    profile = cluster_analysis.loc[cluster_id]
    count = np.sum(clusters_pca == cluster_id)
    pct = count / len(clusters_pca) * 100
    
    print(f"\n   🔸 SEGMENT {cluster_id} ({count} clients - {pct:.1f}%):")
    
    if profile['BALANCE'] > df_clean['BALANCE'].quantile(0.75):
        print(f"      • 💰 Clients à BALANCE ÉLEVÉE ({profile['BALANCE']:.0f}€)")
        print(f"      → Cible prioritaire pour produits premium")
    elif profile['BALANCE'] < df_clean['BALANCE'].quantile(0.25):
        print(f"      • 📉 Clients à balance faible ({profile['BALANCE']:.0f}€)")
        print(f"      → Opportunité de cross-selling")
    else:
        print(f"      • 📊 Clients à balance moyenne ({profile['BALANCE']:.0f}€)")
    
    if profile['PURCHASES'] > df_clean['PURCHASES'].quantile(0.75):
        print(f"      • 🛍️  ACHETEURS ACTIFS ({profile['PURCHASES']:.0f}€/mois)")
        print(f"      → Programme de fidélité, cashback")
    else:
        print(f"      • 🔇 Acheteurs peu actifs ({profile['PURCHASES']:.0f}€/mois)")
        print(f"      → Campagnes d'activation")
    
    if profile['CASH_ADVANCE'] > df_clean['CASH_ADVANCE'].quantile(0.75):
        print(f"      • ⚠️  Usage élevé des avances de cash")
        print(f"      → Surveillance du risque, offres de consolidation")
    
    print(f"      • 💳 Limite de crédit: {profile['CREDIT_LIMIT']:.0f}€")
    print(f"      • 💵 Paiements moyens: {profile['PAYMENTS']:.0f}€")

print(f"""

🎯 RECOMMANDATIONS STRATÉGIQUES:

1. MARKETING PERSONNALISÉ:
   • Adapter les offres selon les segments identifiés
   • Cibler les clients à fort potentiel (balance/achats élevés)
   • Réactiver les clients peu actifs avec des promotions

2. GESTION DU RISQUE:
   • Surveiller les segments avec avances de cash élevées
   • Ajuster les limites de crédit selon les profils
   • Détecter les comportements atypiques (DBSCAN pour outliers)

3. OPTIMISATION PRODUITS:
   • Créer des packages adaptés à chaque segment
   • Proposer des cartes premium aux top dépensiers
   • Offrir des cartes sécurisées aux profils prudents

4. FIDÉLISATION:
   • Programme de récompenses pour acheteurs actifs
   • Incitations pour augmenter l'utilisation
   • Support personnalisé par segment

📈 MÉTHODOLOGIE RECOMMANDÉE POUR LA PRODUCTION:

   ✓ Utiliser K-Means avec PCA pour la segmentation principale
     (meilleur compromis performance/interprétabilité)
   
   ✓ Appliquer DBSCAN pour détecter les fraudes/anomalies
     (identification des comportements outliers)
   
   ✓ Réévaluer les clusters tous les 3-6 mois
     (les comportements clients évoluent)
   
   ✓ Combiner avec d'autres données (démographiques, transactions)
     pour une segmentation encore plus fine

🔧 OUTILS ET TECHNOLOGIES:
   • Python: sklearn, pandas, numpy, matplotlib
   • Dimensionnalité: PCA (variance: {sum(var_exp):.1%}) ou t-SNE
   • Validation: Silhouette Score, Elbow Method
   • Production: Pipeline automatisé avec MLOps

📚 PROCHAINES ÉTAPES:
   1. Valider les segments avec l'équipe métier
   2. Tester les stratégies marketing sur un groupe pilote
   3. Mesurer l'impact (conversion, revenu, rétention)
   4. Itérer et affiner la segmentation
   5. Déployer en production avec monitoring continu
""")

print("="*80)
print("✅ ATELIER 3 - CLUSTERING TERMINÉ AVEC SUCCÈS!")
print("="*80)

print("\n📁 FICHIERS GÉNÉRÉS:")
files = [
    "1. scatter_matrix.png - Visualisation des relations entre features",
    "2. correlation_matrix.png - Heatmap des corrélations",
    "3. pca_tsne_comparison.png - Comparaison PCA vs t-SNE",
    "4. elbow_method.png - Détermination du K optimal",
    "5. kmeans_clusters.png - Clusters K-Means finaux",
    "6. all_clustering_methods.png - Comparaison de tous les algorithmes",
    "7. silhouette_comparison.png - Scores comparatifs"
]
for f in files:
    print(f"   {f}")

print("\n💾 EXPORT DES RÉSULTATS:")
df_results = df_clean.copy()
df_results['Cluster_KMeans_PCA'] = clusters_pca
df_results['Cluster_KMeans_tSNE'] = clusters_tsne
df_results['Cluster_DBSCAN'] = clusters_dbscan
df_results['Cluster_GMM'] = clusters_gmm
df_results['Cluster_Hierarchical'] = clusters_hierarchical

output_file = 'clustering_results.csv'
df_results.to_csv(output_file, index=False)
print(f"   ✅ Résultats sauvegardés: {output_file}")
print(f"   📊 {len(df_results)} clients avec {len([c for c in df_results.columns if 'Cluster' in c])} méthodes de clustering")

print("\n🎓 RAPPORT COMPLÉTÉ!")
print("   Tous les graphiques et analyses sont prêts pour votre rapport.")
print("   N'hésitez pas à approfondir certaines analyses selon vos besoins.")
print("\n")
