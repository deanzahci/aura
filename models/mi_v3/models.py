from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier,
    GradientBoostingClassifier, VotingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression


def get_classifiers():
    return {
        "LDA": LDA(),
        "LDA_Shrink": LDA(solver="lsqr", shrinkage="auto"),
        "SVM": SVC(probability=True, random_state=42),
        "SVM_Linear": SVC(kernel="linear", probability=True, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(),
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42),
        "LogReg_Elastic": LogisticRegression(max_iter=10000, random_state=42, solver="saga", penalty="elasticnet", l1_ratio=0.5),
        "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=50, random_state=42),
    }


def get_param_grids():
    return {
        "SVM": {'kernel': ['rbf'], 'C': [0.1, 0.5, 1, 2, 5, 10], 'gamma': ['scale', 'auto'], 'class_weight': [None, 'balanced']},
        "SVM_Linear": {'C': [0.05, 0.1, 0.5, 1, 2, 5, 10], 'class_weight': [None, 'balanced']},
        "RandomForest": {'n_estimators': [100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5]},
        "KNN": {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
        "LogisticRegression": {'C': [0.1, 1, 10], 'solver': ['liblinear'], 'class_weight': [None, 'balanced']},
    "LogReg_Elastic": {'C': [0.05, 0.1, 0.5, 1, 2, 5, 10], 'l1_ratio': [0.2, 0.5, 0.8], 'class_weight': [None, 'balanced']}
    }
