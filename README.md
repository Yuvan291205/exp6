# Exp: 06 - Holt-Winters Method
#### Name: YUVAN M  
#### Reg.No: 212223240188

## Aim:
To implement the Holt-Winters Method Model using Python on a coffee sales dataset.

## Algorithm:
1. Import the necessary libraries.  
2. Load the dataset (`index_1.csv`), parse the `datetime` column, set it as index.  
3. Resample data to monthly frequency (`MS`).  
4. Plot the time series and check trend/seasonality.  
5. Split the data into train and test sets.  
6. Create a Holt-Winters model, train with train data, and evaluate predictions against test data.  
7. Build a final model, forecast future sales, and visualize results.  

## Program:
```
# 📈 Time Series Analysis and Holt-Winters Forecasting for car.csv

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose

# ----------------------------------------------------------
# 1️⃣ Load the dataset
data = pd.read_csv("car.csv", parse_dates=["Date"])
data.head()

# ----------------------------------------------------------
# 2️⃣ Set 'Date' as index
data = data.set_index("Date")

# ----------------------------------------------------------
# 3️⃣ Resample to monthly average Price
data_monthly = data["Price ($)"].resample("MS").mean()  # Month Start frequency
print(data_monthly.head())

# ----------------------------------------------------------
# 4️⃣ Plot monthly average price
data_monthly.plot(title="Monthly Average Car Price", figsize=(10,4))
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.show()

# ----------------------------------------------------------
# 5️⃣ Scale the data for better model performance
scaler = MinMaxScaler()
scaled_data = pd.Series(
    scaler.fit_transform(data_monthly.values.reshape(-1,1)).flatten(),
    index=data_monthly.index
)

# Plot scaled data
scaled_data.plot(title="Scaled Monthly Average Car Price", figsize=(10,4))
plt.xlabel("Date")
plt.ylabel("Scaled Price")
plt.show()

# ----------------------------------------------------------
# 6️⃣ Seasonal decomposition
decomposition = seasonal_decompose(data_monthly, model="additive", period=3)
decomposition.plot()
plt.suptitle("Seasonal Decomposition of Car Price")
plt.show()

# ----------------------------------------------------------
# 7️⃣ Train-test split (80% train, 20% test)
train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

# ----------------------------------------------------------
# 8️⃣ Holt-Winters model training
# Add a tiny shift to avoid zeros in multiplicative model for train data
shifted_train_data = train_data + 1e-3
model = ExponentialSmoothing(shifted_train_data, trend="add", seasonal="mul", seasonal_periods=3)
model_fit = model.fit()

# Forecast test data
test_predictions = model_fit.forecast(len(test_data))

# Plot train, test, and predictions
ax = train_data.plot(label="Train", figsize=(10,4))
test_data.plot(ax=ax, label="Test")
test_predictions.plot(ax=ax, label="Predictions")
ax.legend()
plt.title("Holt-Winters Forecast (Test vs Train)")
plt.show()

# ----------------------------------------------------------
# 9️⃣ Evaluate model performance
rmse = np.sqrt(mean_squared_error(test_data, test_predictions))
mean_val = test_data.mean()
std_val = test_data.std()

print(" Model Performance Metrics:")
print("RMSE:", rmse)
print("Mean:", mean_val)
print("Standard Deviation:", std_val)

# ----------------------------------------------------------
# 🔟 Final model on full data
shifted_data = scaled_data + 1e-3  # tiny shift to avoid zeros in multiplicative model
final_model = ExponentialSmoothing(
    shifted_data, trend="add", seasonal="mul", seasonal_periods=3
).fit()

# Forecast next 3 months
future_predictions = final_model.forecast(3)

# Plot final forecast
ax = scaled_data.plot(label="Observed", figsize=(10,4))
future_predictions.plot(ax=ax, label="Future Forecast", style="--")
plt.title("Holt-Winters Forecast for Next 3 Months")
plt.xlabel("Date")
plt.ylabel("Scaled Price")
plt.legend()
plt.show()

```
## Output:
<img width="846" height="409" alt="download" src="https://github.com/user-attachments/assets/8609feb9-031f-4ac1-b4c5-835f60c668d7" />
<img width="868" height="409" alt="download" src="https://github.com/user-attachments/assets/771ae508-8347-4c68-8010-e1e9770f51f9" />
<img width="629" height="475" alt="download" src="https://github.com/user-attachments/assets/5e9f461c-de1a-41f8-9324-1eb3d1fbfd68" />
<img width="826" height="409" alt="download" src="https://github.com/user-attachments/assets/7a854a52-781d-429c-a911-1629adab43c8" />
<img width="846" height="409" alt="download" src="https://github.com/user-attachments/assets/c0bd9463-cee0-42e2-8bd1-2c882e94d1c7" />



## Result:
Thus the program runs successfully using the Holt-Winters Method model on the coffee sales dataset.
