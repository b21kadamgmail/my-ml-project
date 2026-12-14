from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

features, labels = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels
)

model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

print(f"Test accuracy: {model.score(X_test, y_test):.1%}")