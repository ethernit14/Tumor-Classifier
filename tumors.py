# --- Logistic Regression ---
# Tumors
import numpy as np
import pandas as pd

df = pd.read_excel('tumors_advanced.xlsx')

df['size_sq'] = df['tumor_size_cm'] ** 2
df['size_growth'] = df['tumor_size_cm'] * df['growth_rate_cm_month']
df['age_toughness'] = df['age'] * df['toughness_score']

X = df.drop('label', axis=1).values
y = df['label'].values

indices = np.arange(X.shape[0])
np.random.shuffle(indices)

X = X[indices]
y = y[indices]

X_train = X[:800]
X_test = X[800:]

y_train = y[:800]
y_test = y[800:]

features_list = ["Tumor Size", "Patients Age", "Is Rough", "Toughness", "Is Heterogeneous", "Growth Rate", "Label"]
feature_limits = [[0.1,13.48],[18,89],[0,1],[1.0,10.0],[0,1],[0.0,3.0],[0,1]]


def gradient_descent(xtrain, ytrain, features, limits):
    global w
    global b
    global means
    global devs

    xtrain_copy = xtrain.copy()

    targets = ytrain

    means = []
    devs = []

    n = xtrain.shape[1]
    m = xtrain.shape[0]


    # Feature Scaling - Mean Normalization
    for i in range(n):
        avg = np.mean(xtrain[:,i])
        std_dev = np.std(xtrain[:,i])

        means.append(avg)
        devs.append(std_dev)


        xtrain_copy[:,i] = (xtrain[:,i] - avg) / std_dev

    w = np.zeros(n)
    b = 0.0
    alpha = 0.001
    lambda_ = 10

    cost_history = []
    iterations_list = []

    # Training loop
    print()
    print("Training Loop...")
    for i in range(0,100000):
        predictions = 1 /(1 + np.exp(-(np.dot(xtrain_copy, w) + b)))


        # Gradient Descent
        error = predictions - ytrain
        diff_Jw = (1/m) * np.dot(xtrain_copy.T, error) + (lambda_/m) * w
        diff_Jb = (1/m) * np.sum(error)


        tmp_w = w - alpha * diff_Jw
        tmp_b = b - alpha * diff_Jb

        w = tmp_w
        b = tmp_b
            

        if i % 5000 == 0:
            epsilon = 1e-15 # Log(0) error
            current_cost = - (1/m) * np.sum(ytrain * np.log(predictions + epsilon) + (1 - ytrain) * np.log(1 - predictions + epsilon))

            print(f"Iteration {i:5}: Cost = {current_cost:.6f}")

    print()
    print(f" Weight is :{w}")
    print(f" Bias is :{b:.4f} ")

    
gradient_descent(X_train, y_train, features_list, feature_limits)


while True:
    input_action = int(input("Accuracy(0) or Test(1): "))

    if input_action == 0:
        x_test_scaled = (X_test - means) / devs

        z_test = np.dot(x_test_scaled, w) + b
        y_prob = 1 / (1 + np.exp(-z_test))
        y_pred = (y_prob >= 0.25).astype(int)

        tp = np.sum((y_pred == 1) & (y_test == 1)) # True Positive
        tn = np.sum((y_pred == 0) & (y_test == 0)) # True Negative
        fp = np.sum((y_pred == 1) & (y_test == 0)) # False Positive
        fn = np.sum((y_pred == 0) & (y_test == 1)) # False Negative !!!

        accuracy = (tp + tn) / len(y_test) * 100
        precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0

        print("\n" + "="*30)
        print(f" LOGISTIC REGRESSION REPORT")
        print("="*30)
        print(f" Total Test Cases    : {len(y_test)}")
        print(f" Overall Accuracy    : %{accuracy:.2f}")
        print("-"*30)
        print(f" [TP] Correct Malignant: {tp}")
        print(f" [TN] Correct Benign   : {tn}")
        print(f" [FP] False Alarms     : {fp} (Risky)")
        print(f" [FN] Missed Cases     : {fn} (Very Dangerous!)")
        print("-"*30)
        print(f" Precision  : %{precision:.2f}")
        print(f" Recall  : %{recall:.2f}")
        print("="*30)

    elif input_action == 1:
        features=[]
        for i in range(len(features_list)-1):
            feature = float(input(f"{features_list[i]}: "))
            features.append(feature)

        size = features[0]
        age = features[1]
        tough = features[3]
        growth = features[5]

        features.append(size ** 2)          # Size^2
        features.append(size * growth)      # Size * Growth
        features.append(age * tough)        # Age * Toughness
        
        x_features = np.array(features)
        x_features_scaled = (x_features - means) / devs

        target = 1 / (1 + np.exp(-(np.dot(x_features_scaled, w) + b)))
        if target >= 0.5:
            targetted_label = 1
            correction = 0
        else:
            targetted_label = 0
            correction = 1

        print("-" * 30)
        print(f" Predicted Label: {targetted_label} with {abs(correction - target) * 100:.2f}% ")
        print("-" * 30)