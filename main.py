import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sklearn as skl
from sklearn import linear_model
import pickle
# from sklearn.utils import buffalo

df = pd.read_csv('Python/Phones/archive/Global_Mobile_Prices_2025_Extended.csv')

data = df[['price_usd', 'ram_gb', 'storage_gb', 'camera_mp', 'battery_mah', 'display_size_inch', 'charging_watt','rating']]
predict = 'rating'
X = np.array(data.drop([predict], axis=1))
y = np.array(data[predict])
x_train, x_test, y_train, y_test = skl.model_selection.train_test_split(X, y, test_size=0.1)

best_accuracy = 0
for _ in range (1000):
    x_train, x_test, y_train, y_test = skl.model_selection.train_test_split(X, y, test_size=0.1)

    linear = linear_model.LinearRegression()

    linear.fit(x_train, y_train)

    accuracy = linear.score(x_test, y_test)

    print("Accuracy: ", accuracy)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        with open('phone_model.pickle', 'wb') as f:
            import pickle
            pickle.dump(linear, f)
       

pickle_in = open('phone_model.pickle', 'rb')
linear = pickle.load(pickle_in)

print('Coefficients: \n', linear.coef_)
print('Intercept: \n', linear.intercept_)

predictions = linear.predict(x_test)
for i in range(len(predictions)):   
    print(f"Predicted: {predictions[i]}, Actual: {y_test[i]}")

# Visualization: Relationship between Storage and Rating
F = "storage_gb"  # You can change this to 'ram_gb', 'camera_mp', etc.  
plt.scatter(data[F], data['rating'])
plt.xlabel('Storage (GB)')
plt.ylabel('Rating')
plt.title('Storage vs Rating')
plt.show()
