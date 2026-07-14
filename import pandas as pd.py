import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def main():
    df = pd.read_csv("Titanic-Dataset.csv")
    print(df.head())
    df.info()
    print(df.describe())
    print(df.isnull().sum())

    df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1, inplace=True)
    print(df.head())

    df["Age"] = df["Age"].fillna(df["Age"].mean())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    print(df.isnull().sum())

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

    print(df.head())

    y = df["Survived"]
    X = df.drop("Survived", axis=1)

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train, y_train)

    y_pred = knn_model.predict(X_test)

    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix — Accuracy: {round(accuracy_score(y_test, y_pred), 2)}")
    plt.xlabel("Tahmin (y_pred)")
    plt.ylabel("Gerçek (y_test)")
    plt.show()

    print(classification_report(y_test, y_pred))

    cv_scores = cross_val_score(knn_model, X_scaled, y, cv=10, scoring="accuracy")
    print("CV Scores:", cv_scores)
    print("Ortalama CV Accuracy:", round(np.mean(cv_scores), 4))

    param_grid = {"n_neighbors": range(1, 31)}
    grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=10, scoring="accuracy")
    grid_search.fit(X_scaled, y)

    best_k = grid_search.best_params_["n_neighbors"]
    print("En iyi K değeri:", grid_search.best_params_)
    print("En iyi CV Accuracy:", round(grid_search.best_score_, 4))

    final_model = KNeighborsClassifier(n_neighbors=best_k)
    final_model.fit(X_train, y_train)
    y_pred_final = final_model.predict(X_test)

    final_cv = cross_val_score(final_model, X_scaled, y, cv=10, scoring="accuracy")

    print("=== İLK MODEL (K=5) ===")
    print("Test Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("CV Accuracy:", round(np.mean(cv_scores), 4))

    print(f"\n=== FİNAL MODEL (K={best_k}) ===")
    print("Test Accuracy:", round(accuracy_score(y_test, y_pred_final), 4))
    print("CV Accuracy:", round(np.mean(final_cv), 4))


if __name__ == "__main__":
    main()
