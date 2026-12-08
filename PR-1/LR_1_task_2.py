import numpy as np
from sklearn import preprocessing

# Варіант 3 (таблиця 1)
input_data = np.array([[1.3, -3.9, 6.5],
                       [-4.9, -2.2, 1.3],
                       [2.2, 6.5, -6.1],
                       [-5.4, -1.4, 2.2]])
threshold = 1.1

# Бінаризація
data_binarized = preprocessing.Binarizer(threshold=threshold).transform(input_data)
print("Binarized data (threshold = %.1f):\n" % threshold, data_binarized)

# Виключення середнього
print("\nBEFORE: ")
print("Mean =", input_data.mean(axis=0))
print("Std deviation =", input_data.std(axis=0))
data_scaled = preprocessing.scale(input_data)
print("\nAFTER: ")
print("Mean =", data_scaled.mean(axis=0))
print("Std deviation =", data_scaled.std(axis=0))

# Масштабування MinMax
data_scaler_minmax = preprocessing.MinMaxScaler(feature_range=(0, 1))
data_scaled_minmax = data_scaler_minmax.fit_transform(input_data)
print("\nMin max scaled data:\n", data_scaled_minmax)

# Нормалізація
data_normalized_l1 = preprocessing.normalize(input_data, norm='l1')
data_normalized_l2 = preprocessing.normalize(input_data, norm='l2')
print("\nl1 normalized data:\n", data_normalized_l1)
print("\nl2 normalized data:\n", data_normalized_l2)
