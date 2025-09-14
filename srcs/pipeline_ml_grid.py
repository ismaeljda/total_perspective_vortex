from preprocessing import EEGLoader
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from mne.decoding import CSP
import pickle
import numpy as np

# Charger le df
with open("df_preprocessed.pkl", "rb") as f:
    df = pickle.load(f)

X = df.drop(columns=['label']).values
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Définir le pipeline de base
csp = CSP(reg=None, log=True, norm_trace=False)  # n_components sera testé
csp.verbose = False 
lda = LDA()  # shrinkage et solver seront testés

pipeline = Pipeline([
    ('csp', csp),
    ('clf', lda)
])

# Définir la grille de paramètres
param_grid = {
    'csp__n_components': [2, 4, 6, 8],  # nombre de composantes CSP
    'clf__solver': ['lsqr', 'eigen'],
    'clf__shrinkage': [None, 'auto', 0.1, 0.5]
}

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train, y_train)

print("Meilleurs paramètres :", grid.best_params_)
print("Accuracy sur test :", grid.score(X_test, y_test))
