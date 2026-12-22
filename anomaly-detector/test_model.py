import numpy as np

from sklearn.ensemble import IsolationForest

X_train = np.random.normal(
    loc=0,
    scale=1,
    size=(200, 9)
)

X_test = np.array([
    [0.1, 0.2, 0.1, 0.0, 0.2,
     0.1, 0.1, 0.2, 0.0],

    [10, 12, 15, 20, 18,
     16, 19, 14, 20]
])

model = IsolationForest(
    contamination=0.02,
    random_state=42
)

model.fit(X_train)

print("Predictions:")
print(model.predict(X_test))

print("Scores:")
print(model.decision_function(X_test))
