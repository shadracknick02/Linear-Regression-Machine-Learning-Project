import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sklearn as skl
from sklearn import linear_model

df = pd.read_csv('Python/Phones/archive/Global_Mobile_Prices_2025_Extended.csv')

data = df[['price_usd', 'ram_gb', 'storage_gb', 'camera_mp', 'battery_mah', 'display_size_inch', 'charging_watt','rating']]
predict = 'rating'
X = np.array(data.drop([predict], axis=1))
y = np.array(data[predict])

x_train, x_test, y_train, y_test = skl.model_selection.train_test_split(X, y, test_size=0.1)
linear_model = linear_model.LinearRegression()
linear_model.fit(x_train, y_train)
accuracy = linear_model.score(x_test, y_test)

print("Accuracy: ", accuracy)
print('Coefficients: \n', linear_model.coef_)
print('Intercept: \n', linear_model.intercept_)

plt.scatter(data['storage_gb'], data['rating'])
plt.xlabel('Storage (GB)')  
plt.ylabel('Rating')
plt.title('Storage vs Rating')
plt.show()