import pandas as pd
import numpy as np
from sklearn import preprocessing

def get_batches(data, batch_size):
    n = len(data)
    get_X = lambda z: z[0]
    get_y = lambda z: z[1]
    for i in range(0, n, batch_size):
        batch = data[i:i+batch_size]
        yield np.array([get_X(b) for b in batch]), np.array([get_y(b) for b in batch])  

def read_data(filpath):
    data = pd.read_csv(filpath)

    del data['date']
    del data['Load_Type']
    le = preprocessing.LabelEncoder()
    data['WeekStatus'] = np.clip(le.fit_transform(data.WeekStatus), 0.0, 1.0)
    data['Day_of_week'] = np.clip(le.fit_transform(data.Day_of_week), 0.0, 1.0)
    
    scaler = preprocessing.StandardScaler()
    columns_to_scale = ['Lagging_Current_Reactive.Power_kVarh',
                    'Leading_Current_Reactive_Power_kVarh',
                    'CO2(tCO2)', 'Lagging_Current_Power_Factor',
                    'Leading_Current_Power_Factor', 'NSM', 'Usage_kWh']
    data[columns_to_scale] = scaler.fit_transform(data[columns_to_scale])

    y = data.Usage_kWh
    del data['Usage_kWh']
    y = y.to_numpy()
    X = data.to_numpy()

    return X, y