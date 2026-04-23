from sklearn.datasets import load_iris
iris=load_iris()
X = iris.data
y = iris.target
print(iris.feature_names, iris.target_names)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("predictions:", y_pred[:5])
print("True labels:", y_test[:5])
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.savefig('../output/confusion_matrix.png')
import joblib
joblib.dump(model, 'trained_model.pkl')
import joblib
from sklearn.ensemble import RandomForestClassifier # Example model
model = RandomForestClassifier ()
model.fit(X_train, y_train)
joblib.dump(model, 'my_awesome_model.pkl' )
print("Model saved successfully!")