import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("predictive_maintenance_project/data/engine_data.csv")

# Keep numerical sensor columns as they are.
# The model's preprocessing pipeline will handle any required preprocessing during training.
# Streamlit will supply the same sensor features during prediction.

X = df.drop(columns=["Engine Condition"])
y = df["Engine Condition"]

# Split the data into training and testing sets.
# Stratification preserves the normal/failure ratio.
# stratify=y keeps the target class ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
print("Training features shape:", Xtrain.shape)
print("Testing features shape:", Xtest.shape)
print("Training target distribution:")
print(ytrain.value_counts().sort_index())
print("Testing target distribution:")
print(ytest.value_counts().sort_index())
