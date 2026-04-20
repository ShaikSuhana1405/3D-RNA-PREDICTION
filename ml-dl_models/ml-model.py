from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from data_loader import load_data
from utils import prepare_X, prepare_y

# Load data
sequences, structures = load_data(max_samples=1000)

X = prepare_X(sequences)
y = prepare_y(structures)

# simplify target (predict first position)
y = y[:, 0]
# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)

print("ML Accuracy:", accuracy_score(y_test, y_pred))