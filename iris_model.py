"""Classify Iris species. Usage: python iris_model.py [IRIS.csv]"""
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "IRIS.csv")
X, y = df.drop(columns="species"), df["species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "K-nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Random forest": RandomForestClassifier(random_state=SEED),
}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
scores = {}
print("Cross-validation on training data")
for name, model in models.items():
    s = cross_val_score(model, X_train, y_train, cv=cv)
    scores[name] = s.mean()
    print(f"  {name:22s} {s.mean():.3f} +/- {s.std():.3f}")

best = max(scores, key=scores.get)
pred = models[best].fit(X_train, y_train).predict(X_test)
print(f"\nSelected: {best}\nTest accuracy: {accuracy_score(y_test, pred):.3f}")
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))

final = models[best].fit(X, y)
joblib.dump(final, "iris_model.joblib")
flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
print("Example prediction:", final.predict(flower)[0])
