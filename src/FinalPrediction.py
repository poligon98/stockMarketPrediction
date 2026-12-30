import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.metrics import RootMeanSquaredError
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
import requests
import json


HCA_Weekly = requests.get("https://www.alphavantage.co/query?function=TIME_SERIES_WEEKLY&symbol=HCA&apikey=4IDNZBFE9J58UE0Z").json()
HCA_Earning = requests.get("https://www.alphavantage.co/query?function=EARNINGS&symbol=HCA&apikey=4IDNZBFE9J58UE0Z").json()
HCA_Balance = requests.get("https://www.alphavantage.co/query?function=BALANCE_SHEET&symbol=HCA&apikey=4IDNZBFE9J58UE0Z").json()
HCA_Income = requests.get("https://www.alphavantage.co/query?function=INCOME_STATEMENT&symbol=HCA&apikey=4IDNZBFE9J58UE0Z").json()

HCA_Weekly = pd.DataFrame(HCA_Weekly["Weekly Time Series"]).transpose()
HCA_Weekly = HCA_Weekly.astype(float)
HCA_Weekly = HCA_Weekly.iloc[::-1]
HCA_Weekly.rename(columns={"1. open": "Open", "2. high": "High", "3. low": "Low", "4. close": "Close", "5. volume": "Volume"}, inplace=True)
HCA_Weekly["Dates"] = pd.to_datetime(HCA_Weekly.index)
HCA_Weekly.index = pd.to_datetime(HCA_Weekly.index)

HCA_Balance = pd.DataFrame(HCA_Balance["quarterlyReports"])
HCA_Balance.index = pd.to_datetime(HCA_Balance.loc[:, "fiscalDateEnding"])
HCA_Balance.drop(["fiscalDateEnding", "reportedCurrency"] , axis=1, inplace=True)

HCA_Earning = pd.DataFrame(HCA_Earning["quarterlyEarnings"])
HCA_Earning.index = pd.to_datetime(HCA_Earning.loc[:, "fiscalDateEnding"])
HCA_Earning.drop(["fiscalDateEnding", "reportedDate", "reportTime"] , axis=1, inplace=True)
HCA_Earning = HCA_Earning.astype(float)

HCA_Income = pd.DataFrame(HCA_Income["quarterlyReports"])
HCA_Income.index = pd.to_datetime(HCA_Income.loc[:, "fiscalDateEnding"])
HCA_Income.drop(["fiscalDateEnding", "reportedCurrency"] , axis=1, inplace=True)

HCA_Info = pd.merge(HCA_Income.loc[:, [
    "totalRevenue",
    "grossProfit",
    "netIncome",
    "costOfRevenue"
]].astype(float), HCA_Balance.loc[:, [
    "totalShareholderEquity",
    "totalAssets",
    "totalLiabilities",
    "commonStockSharesOutstanding"
]].astype(float), left_index=True, right_index=True)
HCA_Info["Q_EPS"] = HCA_Earning["reportedEPS"].astype(float)

for i in range(1, 4):
    HCA_Info[f"Q_EPS(t-{i})"] = HCA_Info["Q_EPS"].shift(-i)
    HCA_Info[f"Q_Net_Income(t-{i})"] = HCA_Info["netIncome"].shift(-i)
HCA_Info["TTM_EPS"] = HCA_Info["Q_EPS"] + HCA_Info["Q_EPS(t-1)"] + HCA_Info["Q_EPS(t-2)"] + HCA_Info["Q_EPS(t-3)"]
HCA_Info["TTM_net_income"] = HCA_Info["netIncome"] + HCA_Info["Q_Net_Income(t-1)"] + HCA_Info["Q_Net_Income(t-2)"] + HCA_Info["Q_Net_Income(t-3)"]
HCA_Info["Book_Value_per_Share"] = (HCA_Info.loc[:, "totalAssets"] - HCA_Info.loc[:, "totalLiabilities"]) / HCA_Info.loc[:, "commonStockSharesOutstanding"]
HCA_Info["Revenue_per_share"] = HCA_Info["totalRevenue"] / HCA_Info["commonStockSharesOutstanding"]

# PE Ratio 
HCA_Weekly["PE_Ratio"] = HCA_Weekly["Close"] / HCA_Info["TTM_EPS"].reindex(HCA_Weekly.index, method='ffill')

# ROE
HCA_Info["q_ROE"] = HCA_Info["TTM_net_income"] / HCA_Info["totalShareholderEquity"]
#hca_weekly["ROE"] = hca_financial_info["q_ROE"].reindex(hca_weekly.index, method='ffill')

# ROA
HCA_Info["q_ROA"] = HCA_Info["TTM_net_income"] / HCA_Info["totalAssets"]
#hca_weekly["ROA"] = hca_financial_info["q_ROA"].reindex(hca_weekly.index, method='ffill')

# EPS Growth
HCA_Info["TTM_EPS_(t-1)"] = HCA_Info["TTM_EPS"].shift(-1)
HCA_Info["TTM_EPS_Growth"] = (HCA_Info["TTM_EPS"]/ HCA_Info["TTM_EPS_(t-1)"]) - 1

# Price to Book Ratio
HCA_Weekly["PB_Ratio"] = HCA_Weekly["Close"] / HCA_Info["Book_Value_per_Share"].reindex(HCA_Weekly.index, method='ffill')

# Price to sale ratio
HCA_Weekly["PS_Ratio"] = HCA_Weekly["Close"] / HCA_Info["Revenue_per_share"].reindex(HCA_Weekly.index, method="ffill")

# PE Ratio Relative
#HCA_Weekly["PE_Ratio_Relative"] = hca_weekly["PE_Ratio"].subtract(health_care_info["PE_Ratio"]).div(health_care_info["PE_Ratio"])


def impute_outlier_iqr(data: pd.Series):
    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)
    iqr = q3 - q1

    upper = data[~(data > (q3 + 1.5*iqr))].max()
    lower = data[~(data < (q3 - 1.5*iqr))].min()

    # Impute to mean
    data = data.apply(
        lambda x: data.median() if x < lower or x > upper else x
    )
    return data

from sklearn.linear_model import (LinearRegression, HuberRegressor, RANSACRegressor, TheilSenRegressor)
from sklearn.preprocessing import StandardScaler

def impute_outlier_regression(df):
    df = df.dropna()[::-1]
    X_index = np.array(range(len(df)))
    ransac = RANSACRegressor(random_state=42).fit(X_index.reshape(-1, 1), df)

    chosen = ransac.predict(X_index.reshape(-1, 1))
    residuals = df.to_numpy() - chosen
    residuals_std = np.std(residuals)
    z_scores = residuals/residuals_std

    outliers = np.array(np.where(np.abs(z_scores) > 2))
    imputed_values = ransac.predict(outliers.reshape(-1, 1))

    for i in range(len(imputed_values)):
        df.iloc[outliers[0][i]] = imputed_values[i]

    return df

HCA_Info["q_ROA"] = impute_outlier_regression(HCA_Info["q_ROA"])
HCA_Info["q_ROE"] = impute_outlier_iqr(HCA_Info["q_ROE"])
HCA_Weekly["PB_Ratio"] = impute_outlier_iqr(HCA_Weekly["PB_Ratio"])

# Look backs
def create_lookbacks(df, num_lookback, column):
    for i in range(1, num_lookback + 1):
        df.loc[:, column + '_(t-' + str(i) + ')'] = df.loc[:, column].shift(-i)
    return df

q_cols_to_lookback = {
    "q_ROE": 3,
    "q_ROA": 3,
    "TTM_EPS_Growth": 3,
    "TTM_EPS": 3
}

# Create amount of days/months to look back from
df_to_lookback = HCA_Info.loc[:, q_cols_to_lookback.keys()].dropna()

# for col, lookback in q_cols_to_lookback.items():
#     df_to_lookback = create_lookbacks(df_to_lookback, lookback, col)

HCA_Weekly = pd.merge(HCA_Weekly, df_to_lookback.reindex(HCA_Weekly.index, method='ffill'), left_index=True, right_index=True)
print(HCA_Weekly.tail(5))

# Financial Indicators
def SMA(df_price, lookback):
    sma_list = []
    for i in range(len(df_price)):
        if i + 1 < lookback: # Fill with None as there isnt enough data - lookback is still greater than index
            sma_list.append(None) 
        else:
            window = df_price.iloc[i - lookback + 1:i + 1] # Find the range of price used to calculate for SMA (from current-lookback to current)
            sma = window.mean()
            sma_list.append(sma)

    df_price["SMA"] =sma_list
    return df_price["SMA"]

def EMA(df_price, lookback, smoothing=2):
    ALPHA = smoothing/(lookback + 1)

    initial_sma = SMA(df_price[:lookback], lookback)[-1]
    ema_values = [None] * (lookback - 1)  # The first few will be none as the lookback does not reach that far
    ema_values.append(initial_sma)  # Initial EMA = SMA

    for price in df_price[lookback:]:
        prev_ema = ema_values[-1]
        
        new_ema = (price * ALPHA) + (prev_ema * (1 - ALPHA))
        ema_values.append(new_ema)

    df_price["EMA"] = ema_values

    return df_price["EMA"]

def CreateChange(df, col):
    df[col+"_Change"] = (df[col].shift(1).subtract(df[col])).div(df[col].shift(-1))
    return df[col+"_Change"]

def RSI(df_price, period):
    # Step 1: Calculate price changes
    df_price['change'] = df_price.diff()

    # Step 2: Separate gains and losses
    df_price['gain'] = df_price['change'].clip(lower=0)
    df_price['loss'] = -df_price['change'].clip(upper=0)

    # Step 3: Calculate average gain and loss using SMA for the first RSI value
    df_price['avg_gain'] = df_price['gain'].rolling(window=period).mean()
    df_price['avg_loss'] = df_price['loss'].rolling(window=period).mean()

    # Step 4: Calculate RS and RSI
    df_price['rs'] = df_price['avg_gain'] / df_price['avg_loss']
    df_price['rsi'] = 100 - (100 / (1 + df_price['rs']))

    return df_price["rsi"]

HCA_Weekly["Dates"] = HCA_Weekly.index.copy()
HCA_Weekly.reset_index(inplace=True)
HCA_Weekly.index = HCA_Weekly.index.astype(int)
HCA_Weekly.drop("index", axis=1, inplace=True)
HCA_Weekly["SMA_20"] = SMA(HCA_Weekly["Close"], 20)
HCA_Weekly["SMA_30"] = SMA(HCA_Weekly["Close"], 30)
HCA_Weekly["EMA_20"] = EMA(HCA_Weekly["Close"], 20)
HCA_Weekly["EMA_30"] = EMA(HCA_Weekly["Close"], 30)
HCA_Weekly["Close_Change"] = CreateChange(HCA_Weekly, "Close")
HCA_Weekly["RSI"] = RSI(HCA_Weekly["Close"], 20)
HCA_Weekly["RSI_Group"] = pd.cut(HCA_Weekly["RSI"], bins=[0, 20, 70, 100], labels=["Overbought", "Normal", "Oversold"])
HCA_Weekly = pd.concat([HCA_Weekly, pd.get_dummies(HCA_Weekly["RSI_Group"], prefix="RSI_Group").astype(int)], axis = 1)
HCA_Weekly.drop(columns=["RSI_Group", "RSI"], axis=1, inplace=True)

HCA_Weekly['TTM_EPS_rolling'] = HCA_Weekly['TTM_EPS'].rolling(window=30).mean()
HCA_Weekly['TTM_EPS_Growth_rolling'] = HCA_Weekly['TTM_EPS_Growth'].rolling(window=30).mean()
HCA_Weekly['q_ROE_rolling'] = HCA_Weekly['q_ROE'].rolling(window=30).mean()
HCA_Weekly['q_ROA_rolling'] = HCA_Weekly['q_ROA'].rolling(window=30).mean()

print(HCA_Weekly.tail())

last_date = HCA_Weekly.iloc[-1]
last_date = last_date.loc["Dates"]
HCA_Weekly = HCA_Weekly.loc[:, ["Close", "TTM_EPS_rolling", "q_ROA_rolling", "PS_Ratio", "PE_Ratio"]]

# Make sure that close is in the first column
col = HCA_Weekly.pop('Close') 
HCA_Weekly.insert(0, 'Close', col)  

# Scaling
feature_names = HCA_Weekly.columns
scaler = MinMaxScaler(feature_range=(-1, 1))

def sep_df(df: np.array, window_size_X=10, window_size_Y=1):
  X = []
  y = []
  for i in range(len(df) - window_size_X - window_size_Y):
    X.append(df[i: i + window_size_X])
    y.append(df[i + window_size_X: i + window_size_X + window_size_Y])
  return np.array(X), np.array(y)

hca_weekly_X, hca_weekly_y = sep_df(HCA_Weekly, window_size_X=13, window_size_Y=13)
hca_weekly_X = scaler.fit_transform(hca_weekly_X.reshape(-1, hca_weekly_X.shape[2])).reshape(hca_weekly_X.shape)
hca_weekly_y = scaler.transform(hca_weekly_y.reshape(-1, hca_weekly_y.shape[2])).reshape(hca_weekly_y.shape)

# Split into train-test
hca_week_train_X, hca_week_train_y = hca_weekly_X[:-52], hca_weekly_y[:-52]
hca_week_val_X, hca_week_val_y = hca_weekly_X[-52:], hca_weekly_y[-52:]

params = {
    "lr": 0.0005,
    "n_LSTM_1": 256,
    "n_LSTM_2": 128,
    "n_dense_1": 64,
    "n_epochs": 200,
    "reg_rate": 0.1,
    "recurrent_dropout": 0.2
}

from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed
from tensorflow.keras import regularizers

model = Sequential()
model.add(LSTM(params["n_LSTM_1"], activation='swish', input_shape=(hca_week_train_X.shape[1], hca_week_train_X.shape[2])))
model.add(RepeatVector(hca_week_train_y.shape[1]))
model.add(LSTM(params["n_LSTM_2"], activation='swish', return_sequences = True, recurrent_dropout=params["recurrent_dropout"]))
model.add(Dense(params["n_dense_1"], kernel_regularizer=regularizers.l2(params["reg_rate"])))
model.add(TimeDistributed(Dense(hca_week_train_X.shape[2]))) # OUTPUT -- For the next quarter

model.summary()

from tensorflow.keras.callbacks import EarlyStopping

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    mode='min',
    restore_best_weights=True,
    verbose=1
)
model.compile(loss=MeanSquaredError(), optimizer=Adam(learning_rate=params["lr"]), metrics=[RootMeanSquaredError()])
hist = model.fit(hca_week_train_X, hca_week_train_y, validation_data=(hca_week_val_X, hca_week_val_y), epochs=params["n_epochs"], callbacks=[early_stopping])

prediction = model.predict(np.array(hca_weekly_y[-13:]))
prediction = scaler.inverse_transform(prediction.reshape(-1, prediction.shape[2])).reshape(prediction.shape)
dates = [last_date + pd.to_timedelta(i*7, unit='d') for i in range(1, 14)]
prediction = pd.DataFrame(data={'Prediction_Price': prediction[-1, :, 0]}, index=dates)
prediction.index = prediction.index.strftime('%Y-%m-%d')
prediction = prediction.to_json()
with open("C:/Users/tjchu/Documents/Codes/Visual Studio Code/Stock Market Machine Learning/HCA_Prediction.json", "w") as f:
    json.dump(prediction, f, indent=1)


