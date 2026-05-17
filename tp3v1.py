import pandas as pd 
import seaborn as sb
import matplotlib.pyplot as plt
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN , AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score,davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.manifold import TSNE

dataset = pd.read_csv(r"C:\Users\jook\.vscode\Desktop\master IAA\tp machine learning\IRIS\IRIS.csv")

print(dataset.head())
print(dataset.describe())
print(dataset.dtypes)
print(dataset.shape)
# histogramme
# dataset.hist(figsize=(10,8))
# plt.show()

# boxplot
# plt.figure(figsize=(8,6))
# sb.boxplot(data= dataset.drop("species" , axis=1) )
# plt.title("detection des outliers")
# plt.show()

# matrice de correlation
sb.heatmap(dataset.corr(numeric_only=True), cmap="coolwarm")
plt.show()

# la relation entre deux variables
# sb.scatterplot(x="sepal_length", y="petal_length",data=dataset)
# plt.title("Relation entre sepal_length et  petal_length")
# plt.show()


# PRETRAITEMENT DES DONNEES
# detection des valeur manquantes
print(dataset.isnull().sum())

# gestion valeurs manquantes

# drop_dataset= dataset.dropna()
main_dataset= dataset.fillna(dataset.mean(numeric_only=True))
# median_dataset= dataset.fillna(dataset.median(numeric_only=True))

# KNN
imputer = KNNImputer(n_neighbors=3)
dataset_knn = imputer.fit_transform(dataset.select_dtypes(include=['float64','int64']))

# NORMALISATION /

X= dataset.drop("species" , axis=1)
scaler= MinMaxScaler()
X_min_max= scaler.fit_transform(X)

# convertir en dataframe pour l'affichage
X_min_max= pd.DataFrame(X_min_max,columns=X.columns)
print(X_min_max.head())

#  STANDARDISATION

scaler= StandardScaler()
X_stand= scaler.fit_transform(X)

# convertir en dataframe pour l'affichage
X_stand= pd.DataFrame(X_stand,columns=X.columns)
print(X_stand.head())

#  TRAITEMENT DES VALEURES ABBERANTES

Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1

X_iqr = X[~((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)]

print("Shape après IQR :", X_iqr.shape)

# reduction de demention(PCA)
pca= PCA(n_components=2)
X_pca= pca.fit_transform(X_stand)

# reduction de demention (t-SNE)
tsne = TSNE(n_components=2,random_state=42)
X_tsne = tsne.fit_transform(X_stand)

# FONCTION D'ACTIVATION

def evaluate_model(name, X, labels):
     if len(set(labels)) > 1: 
         sil = silhouette_score(X, labels)
         db = davies_bouldin_score(X, labels)
         print(f"{name}")
         print(f"Silhouette Score: {sil:.3f}")
         print(f"Davies-Bouldin Index: {db:.3f}")
         print("-"*40)

     #     MODELES DE CLUSTERING UTILISER



# Visualisation des clusters (PCA)
def plot_clusters(X_2d, labels, title):
     plt.scatter(X_2d[:, 0],X_2d[:, 1], c=labels , cmap='viridis')
     plt.title(title)
     plt.xlabel("PCA 1")
     plt.ylabel("PCA 2")
     plt.show()


# Visualisation des clusters (T-SNE)
def plot_tsne(X_2d, labels, title):
     plt.scatter(X_2d[:, 0],X_2d[:, 1], c=labels , cmap='viridis')
     plt.title(title)
     plt.xlabel("T-SNE 1")
     plt.ylabel("T-SNE  2")
     plt.show()


# Validation externe
True_labels = dataset["species"]

# 1 k-means

kmeans = KMeans(n_clusters=3,random_state=42)
labels_kmeans=kmeans.fit_predict(X_stand)
evaluate_model("kmeans", X_stand, labels_kmeans)

# Affichage des resultats
plot_clusters(X_pca, labels_kmeans,"kmeans  PCA")
plot_tsne(X_tsne, labels_kmeans,"kmeans T-SNE")


# ARI
ari = adjusted_rand_score(True_labels,labels_kmeans)
print("Adjusted Rand Index ARI" , round(ari,3))

# NMI
nmi = normalized_mutual_info_score(True_labels,labels_kmeans)
print("Normalized Mutual Information NMI" , round(nmi,3))


# 2 DBSCAN

dbscan= DBSCAN(eps=0.8,min_samples=5)
labels_dbscan = dbscan.fit_predict(X_stand)
evaluate_model("DBSCAN",X_stand, labels_dbscan)
plot_clusters(X_pca, labels_dbscan,"dbscan PCA")
plot_tsne(X_tsne, labels_dbscan,"dbscan T-SNE")


# ARI
ari = adjusted_rand_score(True_labels,labels_dbscan)
print("Adjusted Rand Index ARI" , round(ari,3))

# NMI
nmi = normalized_mutual_info_score(True_labels,labels_dbscan)
print("Normalized Mutual Information NMI" , round(nmi,3))
 
# 3 Agglomerative Clustering

agg =AgglomerativeClustering(n_clusters=3)
labels_agg =agg.fit_predict(X_stand)
evaluate_model("Agglomerative",X_stand, labels_agg)
plot_clusters(X_pca, labels_agg,"AGG PCA")
plot_tsne(X_tsne, labels_agg,"AGG T-SNE")

# ARI
ari = adjusted_rand_score(True_labels,labels_agg)
print("Adjusted Rand Index ARI" , round(ari,3))

# NMI
nmi = normalized_mutual_info_score(True_labels,labels_agg)
print("Normalized Mutual Information NMI" , round(nmi,3))


# Gaussian Mixture Model (GMM)

gmm= GaussianMixture(n_components=3,random_state=42)
labels_gmm = gmm.fit_predict(X_stand)
evaluate_model("GMM",X_stand,labels_gmm)
plot_clusters(X_pca, labels_gmm,"GMM PCA")
plot_tsne(X_tsne, labels_gmm,"GMM T-SNE")

# ARI
ari = adjusted_rand_score(True_labels,labels_gmm)
print("Adjusted Rand Index ARI" , round(ari,3))

# NMI
nmi = normalized_mutual_info_score(True_labels,labels_gmm)
print("Normalized Mutual Information NMI" , round(nmi,3))






 






