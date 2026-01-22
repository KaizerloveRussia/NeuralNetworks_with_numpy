from utils.Loss_functions import MSE, RMSE
from utils.read_data import *
import pickle
from Metrics import r_squared
from LSTM import LSTMModel
import matplotlib.pyplot as plt

X, y = read_data('datasets/Steel_industry_data.csv')
X, y = X[25000:35000], y[25000:35000]
model = pickle.load(open('LSTM.pickle', 'rb'))
dataset = list(zip(X, y))
y_pred = np.array([])
for (X_batch, _) in get_batches(dataset, 8):
    y_pred = np.append(y_pred, model.predict(X_batch))

print("R2:", np.round(r_squared(y, y_pred), 2))
print("MSE:", np.round(MSE.get(y_pred, y), 2))
print("RMSE:", np.round(RMSE.get(y_pred, y), 2))
plt.figure(figsize=(12, 6))
plt.plot(y, label='y', color='blue', linewidth=1)
plt.plot(y_pred, label='y_pred', color='green', linewidth=1)
plt.title('График аппроксимации')
plt.xlabel('Время')
plt.ylabel('Энергопотребление, kWh')
plt.tight_layout()
plt.legend()
plt.grid()
plt.show()