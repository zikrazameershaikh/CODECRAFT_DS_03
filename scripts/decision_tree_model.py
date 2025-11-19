

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import os

df = pd.read_csv("../data/bank.csv", sep=';')

print(" First 5 rows:")
print(df.head())


df_encoded = pd.get_dummies(df, drop_first=True)


X = df_encoded.drop('y_yes', axis=1)
y = df_encoded['y_yes']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(
    criterion='entropy', max_depth=4, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n Model Accuracy: {accuracy * 100:.2f}%")

print("\n Classification Report:")
print(classification_report(y_test, y_pred))

print("\n Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


os.makedirs("../outputs", exist_ok=True)

# Save classification report
with open("../outputs/classification_report.txt", "w") as f:
    f.write(f"Model Accuracy: {accuracy * 100:.2f}%\n\n")
    f.write(classification_report(y_test, y_pred))

# Plot and save the decision tree
plt.figure(figsize=(20, 10))
plot_tree(model, filled=True, feature_names=X.columns,
          class_names=['No', 'Yes'])
plt.title("Decision Tree - Bank Marketing Dataset")
plt.savefig("../outputs/decision_tree.png")
plt.show()
