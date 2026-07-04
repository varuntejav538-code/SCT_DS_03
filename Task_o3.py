import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("bank.csv", sep=';')

print("Shape:", df.shape)
print("\nTarget Value Counts:\n", df['y'].value_counts())

# -------------------------------------------------------
# Data Preprocessing
# -------------------------------------------------------

# Encode categorical columns
df_encoded = pd.get_dummies(df, drop_first=True)

# Split features and target
X = df_encoded.drop('y_yes', axis=1)
y = df_encoded['y_yes']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# -------------------------------------------------------
# Train Decision Tree Model
# -------------------------------------------------------

model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# -------------------------------------------------------
# Evaluate Model
# -------------------------------------------------------

y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------------------------------------
# CHART 1: Confusion Matrix
# -------------------------------------------------------

plt.figure(figsize=(6,5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No','Yes'], yticklabels=['No','Yes'])
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('chart1_confusion_matrix.png')
plt.show()

# -------------------------------------------------------
# CHART 2: Decision Tree Visualization
# -------------------------------------------------------

plt.figure(figsize=(20,10))
plot_tree(model, feature_names=X.columns,
          class_names=['No','Yes'],
          filled=True, max_depth=3, fontsize=8)
plt.title('Decision Tree Visualization', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('chart2_decision_tree.png')
plt.show()

# -------------------------------------------------------
# CHART 3: Feature Importance
# -------------------------------------------------------

importances = pd.Series(model.feature_importances_, index=X.columns)
top_features = importances.nlargest(10)

plt.figure(figsize=(10,6))
top_features.plot(kind='barh', color='steelblue', edgecolor='black')
plt.title('Top 10 Feature Importances', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('chart3_feature_importance.png')
plt.show()

print("\n All charts saved successfully!")