
# for data manipulation
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

# for model training, tuning, and evaluation
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

# for model serialization
import joblib
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("predictive_maintenance_experiment")

# Xtrain/Xtest/ytrain/ytest are downloaded from the previous job's artifact
Xtrain = pd.read_csv("Xtrain.csv")
Xtest  = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest  = pd.read_csv("ytest.csv").squeeze()

# List of numerical features in the dataset
numerical_features = [
    'Engine rpm',
    'Lub oil pressure',
    'Fuel pressure',
    'Coolant pressure',
    'lub oil temp',
    'Coolant temp'
]

# Set the class weight to handle class imbalance
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]

# Define the preprocessing steps
preprocessor = make_column_transformer(
    (StandardScaler(), numerical_features)
)

# Define Random Forest model
rf_model = RandomForestClassifier(
    class_weight="balanced",
    random_state=42
)

# Define Gradient Boosting model
gb_model = GradientBoostingClassifier(
    random_state=42
)

# Define hyperparameter grid for Random Forest
rf_param_grid = {
    "randomforestclassifier__n_estimators": [100, 200],
    "randomforestclassifier__max_depth": [None, 10, 20],
    "randomforestclassifier__min_samples_split": [2, 5],
    "randomforestclassifier__min_samples_leaf": [1, 2]
}

# Define hyperparameter grid for Gradient Boosting
gb_param_grid = {
    "gradientboostingclassifier__n_estimators": [100, 200],
    "gradientboostingclassifier__learning_rate": [0.05, 0.1],
    "gradientboostingclassifier__max_depth": [2, 3],
    "gradientboostingclassifier__min_samples_split": [2, 5]
}

# Model pipelines
rf_pipeline = make_pipeline(preprocessor, rf_model)
gb_pipeline = make_pipeline(preprocessor, gb_model)

# Store both models and their parameter grids
models = {
    "RandomForest": (rf_pipeline, rf_param_grid),
    "GradientBoosting": (gb_pipeline, gb_param_grid)
}

best_model = None
best_model_name = None
best_cv_recall = -1

# Start MLflow run
with mlflow.start_run():

    for model_name, (model_pipeline, param_grid) in models.items():

        with mlflow.start_run(run_name=model_name, nested=True):

            # Hyperparameter tuning
            grid_search = GridSearchCV(
                model_pipeline,
                param_grid,
                cv=5,
                scoring="recall",
                n_jobs=-1
            )

            grid_search.fit(Xtrain, ytrain)

            # Log all parameter combinations and their mean test scores
            results = grid_search.cv_results_
            for i in range(len(results["params"])):
                param_set = results["params"][i]
                mean_score = results["mean_test_score"][i]
                std_score = results["std_test_score"][i]

                # Log each combination as a separate MLflow run
                with mlflow.start_run(nested=True):
                    mlflow.log_params(param_set)
                    mlflow.log_metric("mean_test_recall", mean_score)
                    mlflow.log_metric("std_test_recall", std_score)

            # Log best parameters separately in model run
            mlflow.log_params(grid_search.best_params_)
            mlflow.log_param("selection_metric", "recall")
            mlflow.log_metric("best_cv_recall", grid_search.best_score_)

            # Store and evaluate the best model for this algorithm
            tuned_model = grid_search.best_estimator_
            print(f"Best params for {model_name}:", grid_search.best_params_)

            classification_threshold = 0.5

            y_pred_train_proba = tuned_model.predict_proba(Xtrain)[:, 1]
            y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

            y_pred_test_proba = tuned_model.predict_proba(Xtest)[:, 1]
            y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

            train_report = classification_report(
                ytrain, y_pred_train, output_dict=True
            )
            test_report = classification_report(
                ytest, y_pred_test, output_dict=True
            )
            print(f"\nTesting Classification Report for {model_name}:")
            print(classification_report(ytest, y_pred_test))

            # Log the metrics for each model
            mlflow.log_metrics({
                "train_accuracy": train_report["accuracy"],
                "train_precision": train_report["1"]["precision"],
                "train_recall": train_report["1"]["recall"],
                "train_f1-score": train_report["1"]["f1-score"],
                "test_accuracy": test_report["accuracy"],
                "test_precision": test_report["1"]["precision"],
                "test_recall": test_report["1"]["recall"],
                "test_f1-score": test_report["1"]["f1-score"]
            })

            # Compare both models using cross-validation recall
            if grid_search.best_score_ > best_cv_recall:
                best_cv_recall = grid_search.best_score_
                best_model = tuned_model
                best_model_name = model_name

    # Log the best model information in the main run
    mlflow.log_param("best_model_name", best_model_name)
    mlflow.log_metric("best_model_cv_recall", best_cv_recall)

    print("\nBest model selected:", best_model_name)
    print("Best CV Recall:", best_cv_recall)

    # Save the best model next to app.py and log it as an MLflow artifact
    model_path = "predictive_maintenance_project/deployment/best_model.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"Model saved to {model_path}")
