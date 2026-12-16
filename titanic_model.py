"""Predict Titanic survival. Usage: python titanic_model.py [Titanic-Dataset.csv]"""
import sys
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RAW = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
NUM = ["Age", "Fare", "FamilySize", "IsAlone", "HasCabin"]
CAT = ["Pclass", "Sex", "Title", "Embarked"]


def add_features(df):
    df = df.copy()
    title = df["Name"].str.extract(r",\s*([^.]+)\.")[0].str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df["Title"] = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    return df


def make_pipeline(model):
    # All imputing and scaling is fitted on training folds only (no leakage).
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ], sparse_threshold=0)
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("prep", prep), ("model", model)])


def main(path):
    df = pd.read_csv(path)
    X, y = df[RAW], df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "Baseline (majority)": DummyClassifier(),
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=SEED),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=3, max_iter=150, random_state=SEED),
    }
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    scores = {}
    print("Cross-validation on training data")
    for name, m in models.items():
        r = cross_validate(make_pipeline(m), X_train, y_train, cv=cv,
                           scoring=["accuracy", "roc_auc"])
        scores[name] = r["test_accuracy"].mean()
        print(f"  {name:22s} acc {scores[name]:.3f} +/- {r['test_accuracy'].std():.3f}"
              f"   auc {r['test_roc_auc'].mean():.3f}")

    best = max(scores, key=scores.get)
    pipe = make_pipeline(models[best]).fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(f"\nSelected: {best}")
    print(f"Test accuracy {accuracy_score(y_test, pred):.3f}, "
          f"ROC AUC {roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]):.3f}")
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=["Died", "Survived"]))

    imp = permutation_importance(pipe, X_test, y_test, n_repeats=30, random_state=SEED)
    print("Accuracy drop when a column is shuffled")
    print(pd.Series(imp.importances_mean, index=RAW).sort_values(ascending=False).round(3))

    # Refit on all rows for the saved model.
    joblib.dump(make_pipeline(models[best]).fit(X, y), "titanic_model.joblib")


if __name__ == "__main__":
    # Import by module name so the saved model can be loaded from other scripts.
    import titanic_model
    titanic_model.main(sys.argv[1] if len(sys.argv) > 1 else "Titanic-Dataset.csv")
