from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from preprocess import get_splits

X_train, X_test, y_train, y_test = get_splits()

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

train_acc = accuracy_score(y_train, model.predict(X_train))
y_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)

print(f"Train accuracy: {train_acc:.4f}")
print(f"Test accuracy:  {test_acc:.4f}")
print()
print(classification_report(y_test, y_pred))