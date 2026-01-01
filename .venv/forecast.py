import csv
import random
import math

def load_data(path):
    X = []
    y = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            features = [
                float(row['credit_score']),
                1.0 if row['gender'] == 'Male' else 0.0,
                float(row['age']),
                float(row['tenure']),
                float(row['balance']),
                float(row['products_number']),
                float(row['credit_card']),
                float(row['active_member']),
                float(row['estimated_salary'])
            ]
            label = 0 if row['churn'] == '1' else 1
            X.append(features)
            y.append(label)
    return X, y

def normalize(X):
    cols = len(X[0])
    min_vals = [min(x[i] for x in X) for i in range(cols)]
    max_vals = [max(x[i] for x in X) for i in range(cols)]
    for row in X:
        for i in range(cols):
            if max_vals[i] != min_vals[i]:
                row[i] = (row[i] - min_vals[i]) / (max_vals[i] - min_vals[i])
    return X

def train_test_split(X, y, test_ratio=0.2):
    data = list(zip(X, y))
    random.shuffle(data)
    split = int(len(data) * (1 - test_ratio))
    train = data[:split]
    test = data[split:]
    X_train, y_train = zip(*train)
    X_test, y_test = zip(*test)
    return list(X_train), list(y_train), list(X_test), list(y_test)

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def train_logistic(X, y, lr=0.1, epochs=1000):
    weights = [0.0] * len(X[0])
    bias = 0.0
    for _ in range(epochs):
        for xi, yi in zip(X, y):
            z = sum(w * x for w, x in zip(weights, xi)) + bias
            pred = sigmoid(z)
            error = pred - yi
            for i in range(len(weights)):
                weights[i] -= lr * error * xi[i]
            bias -= lr * error
    return weights, bias

def predict(X, weights, bias):
    preds = []
    for xi in X:
        z = sum(w * x for w, x in zip(weights, xi)) + bias
        preds.append(1 if sigmoid(z) >= 0.5 else 0)
    return preds

def evaluate(y_true, y_pred):
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        else:
            fn += 1
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    return accuracy, precision, recall

if __name__ == '__main__':
    X, y = load_data('task4_dataset.csv')
    X = normalize(X)
    X_train, y_train, X_test, y_test = train_test_split(X, y)
    weights, bias = train_logistic(X_train, y_train)
    y_pred = predict(X_test, weights, bias)
    acc, prec, rec = evaluate(y_test, y_pred)
    print('Accuracy:', acc)
    print('Precision:', prec)
    print('Recall:', rec)
