from preprocessing import EEGLoader
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
import pickle
from mne.decoding import CSP

# Charger le df
with open("df_mains_pieds_reels.pkl", "rb") as f:
    df = pickle.load(f)

X_features = df.drop(columns=['label']).values
y = df['label'].values
# Séparer train/test
X_features = df.drop(columns=['label']).values
y = df['label'].values
X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=0.2, random_state=42)

# # Créer le pipeline
# ml_pipeline = Pipeline([
#     ('pca', PCA(n_components=20)),  # réduction dimension
#     ('clf', LogisticRegression(max_iter=1000))  # classificateur
# ])

# CSP
csp = CSP(n_components=4, reg=None, log=True, norm_trace=False)

# # Pipeline avec logistic regression
# ml_pipeline = Pipeline([
#     ('csp', csp),
#     ('clf', LogisticRegression(max_iter=1000))
# ])

# Pipeline avec LDA
ml_pipeline = Pipeline([
    ('csp', csp),
    ('clf', LDA())
])
# Entraînement
ml_pipeline.fit(X_train, y_train)

# Évaluation
score = ml_pipeline.score(X_test, y_test)
print("Accuracy:", score)

# print(df.head())
