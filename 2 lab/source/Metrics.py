import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import auc

def plot_roc_curve(y_scores, y):
    thresholds = np.sort(np.unique(y_scores))
    tpr_dict = {}
    fpr_dict = {}

    for cls in range(10):
        tpr_dict[cls] = []
        fpr_dict[cls] = []
        for threshold in thresholds:
            y_pred = (y_scores[:, cls] >= threshold).astype(int)
            TP = np.sum((y[:, cls] == 1) & (y_pred == 1))
            FP = np.sum((y[:, cls] == 0) & (y_pred == 1))
            TN = np.sum((y[:, cls] == 0) & (y_pred == 0))
            FN = np.sum((y[:, cls] == 1) & (y_pred == 0))
            tpr_dict[cls].append(TP / (TP + FN) if (TP + FN) > 0 else 0)
            fpr_dict[cls].append(FP / (FP + TN) if (FP + TN) > 0 else 0)

    plt.figure(figsize=(8, 6))
    for i in range(10):
        tpr = np.array(tpr_dict[i])
        fpr = np.array(fpr_dict[i])
        plt.plot(fpr, tpr, label=f'{i} (AUC = {auc(fpr, tpr):.2f})')

    plt.plot([0, 1], [0, 1], color='red', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.title('ROC-кривые')
    plt.legend(loc='lower right')
    plt.grid()
    plt.show()

def confusion_matrix(y_pred, y):
    y = np.argmax(y, axis=1)

    true_positives = []
    false_positives = []
    true_negatives = []
    false_negatives = []
    for classs in range(10):
        true_positives.append(np.sum((y == classs) & (y_pred == classs)))
        false_positives.append(np.sum((y != classs) & (y_pred == classs)))
        true_negatives.append(np.sum((y != classs) & (y_pred != classs)))
        false_negatives.append(np.sum((y == classs) & (y_pred != classs)))

    return np.asarray([[true_negatives, false_positives], [false_negatives, true_positives]])

def print_matrix(y_pred, y):
    y = np.argmax(y, axis=1)
    matrix = np.zeros((10, 10))
    for i in range(10):
        for j in range(i, 10):
            s = np.sum((y.reshape(-1) == i) & (y_pred.reshape(-1) == j))
            matrix[i, j] = s
            matrix[j, i] = s

    print(matrix)

def accuracy(matrix):
    M = np.sum(matrix, axis=2)
    true_positives = M[1, 1]
    true_negatives = M[0, 0]
    false_positives = M[0, 1]
    false_negatives = M[1, 0]

    accuracy = (true_positives + true_negatives) / (true_positives + true_negatives + false_positives + false_negatives)
    return accuracy

def precision(matrix):
    true_positives = matrix[1, 1]
    false_positives = matrix[0, 1]

    precision = true_positives / (true_positives + false_positives)
    return precision

def recall(matrix):
    true_positives = matrix[1, 1]
    false_negatives = matrix[1, 0]

    recall = true_positives / (true_positives + false_negatives)
    return recall

def F1(matrix):
    rcl = recall(matrix)
    prec = precision(matrix)
    return 2 * (prec * rcl) / (prec + rcl)