import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    return pd.read_csv(file_path)

def prepare_data(data):
    X = data.drop('target', axis=1)
    y = data['target']
    return X, y

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = [
        ('logistic_regression', LogisticRegression(max_iter=1000)),
        ('random_forest', RandomForestClassifier(n_estimators=100)),
        ('k_neighbors', KNeighborsClassifier(n_neighbors=5)),
        ('support_vector_machine', SVC(probability=True))
    ]

    pipelines = []
    for name, model in models:
        pipeline = Pipeline([('scaler', StandardScaler()), (name, model)])
        pipelines.append((name, pipeline))

    for name, pipeline in pipelines:
        pipeline.fit(X_train_scaled, y_train)
        y_pred = pipeline.predict(X_test_scaled)
        print(f'{name}: {accuracy_score(y_test, y_pred)}')

    best_model = None
    best_accuracy = 0
    for name, pipeline in pipelines:
        grid_search = GridSearchCV(pipeline, {'scaler__with_mean': [True, False], 'scaler__with_std': [True, False]}, cv=5, scoring='accuracy')
        grid_search.fit(X_train_scaled, y_train)
        accuracy = grid_search.best_score_
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = (name, grid_search.best_estimator_)

    print(f'Best model: {best_model[0]} with accuracy {best_accuracy}')

    return best_model[1]

def main():
    data = load_data('data.csv')
    X, y = prepare_data(data)
    model = train_model(X, y)

if __name__ == '__main__':
    main()