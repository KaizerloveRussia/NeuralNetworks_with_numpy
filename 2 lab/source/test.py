import pickle
from read_data import read_data
from Metrics import *
from LeNet5 import LeNet5
import seaborn as sns

if __name__ == '__main__':

    image_file = 'datasets/train-images-idx3-ubyte'
    label_file = 'datasets/train-labels-idx1-ubyte'

    X, y = read_data(image_file, label_file)
    X_test, y_test = X[3500:5000], y[3500:5000]
    model = pickle.load(open('models/LeNet (0.152).pickle', 'rb'))
    y_pred = model.predict(X_test)
    
    matrix = confusion_matrix(y_pred, y_test)
    acc = accuracy(matrix)
    prc = precision(matrix)
    rcl = recall(matrix)
    F1 = F1(matrix)

    print("\nAccuracy", acc)
    print("\nPrecision", prc)
    print("\nRecall", rcl)
    print("\nF1", F1)

    # Визуализация матриц
    fig, axes = plt.subplots(2, 5, figsize=(16, 8))
    axes = axes.flatten()
    for i in range(10):
        sns.heatmap(matrix[:, :, i], annot=True, fmt='d', ax=axes[i], cmap='Greens',
                    xticklabels=['Pred Positive', 'Pred Negative'],
                    yticklabels=['True Positive', 'True Negative'], cbar=False)
        axes[i].set_title(f"Класс: '{i}'")
    plt.tight_layout()
    plt.show()
    plot_roc_curve(model.predict(X_test, loss = True), y_test)

    # Визуализация метрик
    metrics = ['Accuracy', 'Ср. precision', 'Ср. recall', 'Ср. F1']
    values = [acc, np.mean(rcl), np.mean(rcl), np.mean(F1)]
    plt.figure(figsize=(8,5))
    bars = plt.bar(metrics, values, color='green')
    plt.ylim(0, max(values) + 0.1)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0 - .1, yval + .01, round(yval, 2))
    plt.title('Метрики на тестовой выборке')
    plt.ylabel('Значение')
    plt.show()