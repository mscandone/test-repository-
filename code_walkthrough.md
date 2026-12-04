# The Devil Wears Volatility - Code Walkthrough

## Step 1: Loading Packages 

```python
import yfinance as yf 
import pandas as pd
```
Imported yfinance package to pull the luxury house stock prices from Yahoo using the alias as yf and pandas as pd for reshaping and merging data. 

## Step 2
```python
tickers= ["MC.PA", "RMS.PA", "KER.PA", "CFR.SW"]
prices= yf.download(tickers, start= "2010-01-01", end="2026-11-01", auto_adjust= True)["Close"]
prices.to_csv("data/luxury_prices.csv")
```

I created a variable called tickers, which holds the four luxury house stocks I will be focusing on: "MC.PA" (LVMH), "RMS.PA" (Hermes), "KER.PA" (Kering) and "CFR.SW" (Richemont). I created a variable named prices, which downloaded the yfinance information for solely the tickers I specified and the date range for the project. I incorporated auto_adjust to address stocks that split so it doesn't look like their price dropped. I used "Close" to only pull the closing price of each ticker. Lastly, I used to_csv to save a copy of the prices into my data folder, so the project doesn't depend on downloading from Yahoo every time and anyone can rerun it with the same data.

## Step 3
```python
fred_ids= ["VIXCLS", "UMCSENT", "DGS10", "DEXUSEU"]
for f in fred_ids:
    df= pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={f}")
    df.to_csv(f"data/{f}.csv", index= False)

print(prices.shape)
print(prices.head())
print(pd.read_csv("data/VIXCLS.csv").head())

```

Created a for loop using The Federal  Reserve  Bank of St. Louis using four signals/ indicators. "VIXCLS" regards the overall fear of Wall Street. "UMCSENT" regards consumer sentiment. "DGS10" regards the 10-year U.S Treasury Yield and "DEXUSEU" regards the exchange rate between the dollar and the euro because LVMH, Hermes, and Kering all trade in euros and not dollars. Each f in fred_ids refers to a signal and on each pass through it it downloads the data, and saves it to its own csv. Then used index=false so that row numbers are not counted as an extra column. Ended with printing the shape and first five rows of prices then printed the first five rows of the VIX file to ensure it was downloaded correctly. 


## Step 4
```python
prices= pd.read_csv("data/luxury_prices.csv", index_col= 0, parse_dates= True)
prices= prices.ffill()
returns= prices.pct_change()
vol= returns.groupby(returns.index.to_period("M")).std()

print(vol.shape)
vol.head()
```

Began by reading in the luxury prices csv dataset. I used index_col=0 to index off the first column, dates. Parse_dates was used to adjust the dates from strings into real dates. I used ffill to fill each missing price with the last known price, since the Paris and Swiss exchanges have different holidays. Using pct_change allowed me to convert prices into daily returns. The vol variable was created to group the returns that have been converted to pct change by month "M" and take the standard deviation, which gives the monthly volatility for each stock. Lastly, I printed the shape and the first five rows of vol. 

## Step 5

```python
monthly_list= []
for f in fred_ids:
    df= pd.read_csv(f"data/{f}.csv", index_col=0, parse_dates= True)
    monthly_list.append(df.groupby(df.index.to_period("M")).mean())

macro= pd.concat(monthly_list, axis= 1)

macro= macro.loc["2010-01": "2026-10"]

print(macro.shape)
print(macro.isnull().sum())
macro.tail()
```
Began by creating an empty list that will contain the four monthly tables, one per signal. The for loop is used to iterate through each signal. The pd.read_csv opens the file from Step 3 using the dates as row labels. Each signal's table is then grouped by month and averaged, so each signal outputs one value per month. I did this so the signals would line up with the monthly volatility from Step 4. The append function drops each monthly signal table into the list. The pd.concat is used to combine the tables on axis=1, which is side by side. By using the .loc function I am able to select rows by their label, in this instance the month. I used it to keep only January 2010 through October 2026 so the signals match the same months as the stock data.


## Step 6 

```python
vol_long= vol.reset_index().melt(id_vars= "Date", var_name= "stock", value_name= "vol")

vol_long["median_vol"]= vol_long.groupby("stock")["vol"].transform("median")

vol_long["turbulent"]= (vol_long["vol"] > vol_long["median_vol"]).astype(int)

vol_long= vol_long.sort_values(["stock", "Date"])
vol_long["turbulent_next"]= vol_long.groupby("stock")["turbulent"].shift(-1)
```

This step builds what the model is trying to predict. I used reset_index to turn the dates back into a column, then melt to reshape the table from wide to long, so each row is one stock in one month. That way I could work on each stock separately with groupby. Next, I used transform("median") to find each stock's normal volatility. Unlike a regular groupby, which would shrink the table to four rows, transform keeps every row and puts each stock's median next to all of its months. The turbulent column marks a month as 1 if its volatility was above that stock's median, and 0 if not. astype(int) turns True and False into 1 and 0 so the model can use them. I sorted by stock and date so the months were in order, then used shift(-1) to give each month next month's turbulent flag. That turbulent_next column is the target the model predicts. Grouping by stock keeps one stock's last month from grabbing another stock's first month. The median used all the years, including the test years. That's the "sneak peek at the future" limitation from my Discussion.

## Step 7
```python
macro= macro.reset_index().rename(columns= {"observation_date": "Date"})
data= pd.merge(vol_long,macro, on= "Date")

data= data.dropna()
print(data.shape)
print(data["turbulent_next"].mean())
data.head()
```
This step combines the stock volatility table and the signals table into one table called data. First, I used reset_index to turn the months back into a column, and rename to change FRED's column name, "observation_date," to "Date." Both tables need the same column name so pandas knows what to match them on. Then I used merge to join the two tables on Date. Each row is still one stock in one month, but now it also has that month's four signals next to it. Since there are four stocks, each month's signals show up four times, once for each stock. I used dropna to remove any rows with blanks. This mainly drops the last month for each stock, since shift(-1) left it without a next month to predict. Lastly, I printed the shape to check the size of the table, and the mean of turbulent_next, which shows what share of months were turbulent. Since turbulent is based on each stock's median, this should come out close to 50%.

## Step 8
```python
import matplotlib.pyplot as plt

names= {"MC.PA": "LVMH", "RMS.PA": "Hermes", "KER.PA": "Kering", "CFR.SW": "Richemont"}

vol.rename(columns= names).plot(figsize=(10,5), title= "Monthly Volatility of Luxury Stocks (2010-2026)")
plt.ylabel("Typical daily move (STD of daily returns)")
plt.xlabel("Month")
plt.show()
```

This step makes a line chart of each luxury stock's monthly volatility from 2010 to 2026. First, I imported matplotlib as plt, which is the package I used for all my charts. Then I created a dictionary called names that matches each ticker to its brand name, like "MC.PA" to "LVMH." I used rename to swap the tickers for those names so the chart's legend is easy to read for someone who doesn't know the tickers. I plotted vol as a line chart, used figsize to set the size and gave it a title. Then I used ylabel and xlabel to label the axes, and plt.show() to display the chart. This chart is where I spotted the spikes in May 2010 and March 2020, when all four stocks jumped together, and October 2010, when only Hermes spiked.

## Step 9 
```python
signals= ["vol", "VIXCLS", "UMCSENT", "DGS10", "DEXUSEU"]
data.groupby("turbulent_next")[signals].mean()
```

This step checks whether the signals look different in the month before a turbulent month compared to the month before a calm one. I listed the five signals, then used groupby on turbulent_next to split every row into two groups, months followed by a calm month (0) and months followed by a turbulent month (1). Then I took the mean of each signal for both groups so I could compare them side by side.


## Step 10
```python
means= data.groupby("turbulent_next")[["VIXCLS", "UMCSENT"]].mean()
means.index= ["Before a calm month", "Before a turbulent month"]

means.plot(kind= "bar", subplots= True, layout=(1,2), figsize=(10,4), rot= 0, legend= False, title= ["VIX (fear index)", "Consumer Sentiment"])
plt.tight_layout()
plt.show()
```

This step turns the two main signals, the VIX and consumer sentiment, into bar charts. I used the same groupby as Step 9, but only kept those two signals and saved the result as means. Then I renamed the index from 0 and 1 to "Before a calm month" and "Before a turbulent month" so the chart labels make sense to the reader. I used subplots=True to give each signal its own chart, since the VIX and consumer sentiment are on very different scales and would be hard to compare on one chart. layout=(1,2) puts the two charts side by side in one row. legend=False removes the legend since each chart only has one signal, and title gives each chart its own name. Lastly, tight_layout keeps the two charts from overlapping, and plt.show() displays them.

## Step 11
```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data["vol_pct"]= data["vol"] *100
signals= ["vol_pct", "VIXCLS", "UMCSENT", "DGS10", "DEXUSEU"]

train= data[data["Date"].dt.year < 2022]
test= data[data["Date"].dt.year >= 2022]

baseline= accuracy_score(test["turbulent_next"], test["turbulent"])

model_a= LogisticRegression()
model_a.fit(train[["vol_pct"]], train["turbulent_next"])
acc_a= accuracy_score(test["turbulent_next"], model_a.predict(test[["vol_pct"]]))


model_b= LogisticRegression(max_iter= 1000)
model_b.fit(train[signals], train["turbulent_next"])
acc_b= accuracy_score(test["turbulent_next"], model_b.predict(test[signals]))

print("Baseline (same as this month):", round(baseline, 3))
print("Model A (volatility only):", round(acc_a, 3))
print("Model B (volatility + signals):", round(acc_b, 3))
```


This step is where the predicting happens. I brought in LogisticRegression, a model that answers yes or no questions- will next month be turbulent or not  and accuracy_score, which tells me what percent of the model's guesses were right. I multiplied volatility by 100 so it's in percent. The raw numbers were tiny compared to the other signals, so this puts them on a more similar scale. Then I listed the five signals the model gets to use. I split the data by time. The model learns from everything before 2022 and gets tested on 2022 and after. Before testing any models, I set a baseline, which was just a guess that next month will be the same as this month. Model A only gets volatility. Model B gets volatility plus the four Wall Street and Main Street signals. For each one, fit teaches the model on the training years, predict has it make guesses on the test years, and accuracy_score checks those guesses against what actually happened. I gave Model B max_iter=1000 so it had enough time to finish learning with the extra signals. Lastly, I printed all three scores side by side to see which one did best. 



## Step 12
```python
results= pd.Series({"Baseline": baseline, "Model A": acc_a, "Model B": acc_b})
results.plot(kind= "bar", figsize=(7,4), rot=0, title= "Accuracy on 2022 to 2026 test months")
plt.axhline(0.5, color= "gray", linestyle= "--")
plt.ylim(0.4, 0.7)
plt.ylabel("Share of months guessed right")
plt.show()
```

This step turns the three scores into a bar chart so they're easy to compare. I put the baseline, Model A and Model B scores into a pandas Series, which is basically a single labeled column, and then plotted it as a bar chart. rot=0 keeps the labels flat so they're easy to read, and figsize sets the size of the chart. I used axhline to draw a dashed gray line at 50%. That line is a coin flip, so any bar above it is doing better than random guessing. I used ylim to start the y-axis at 40% instead of 0 so the differences between the bars are easier to see. The tradeoff is that it makes the gaps look bigger than they really are, which is why I noted it under the chart in my readme.

## Step 13 
```python
coefs= pd.Series(model_b.coef_[0], index= signals)
coefs.sort_values()
```

This step pulls out the weights Model B learned for each signal, so I can see which ones pushed its predictions toward turbulent and which pushed toward calm. coef_ holds the weights the model learned during fit. I used [0] because coef_ comes back as a table with one row, and I only needed that row. I put the weights into a pandas Series with the signal names as labels so it's clear which weight belongs to which signal. Lastly, sort_values puts them in order from smallest to largest. A positive weight points toward a turbulent month and a negative weight points toward a calm one. Since the signals are measured in different units, I focused on the direction of each weight more than its size.


## Step 14
```python
test=test.copy()
test["Baseline"]= (test["turbulent"]== test["turbulent_next"]).astype(int)
test["Model A"]= (model_a.predict(test[["vol_pct"]])== test["turbulent_next"]).astype(int)
test["Model B"]= (model_b.predict(test[signals])== test["turbulent_next"]).astype(int)

by_stock= test.groupby("stock")[["Baseline", "Model A", "Model B"]].mean()
by_stock= by_stock.rename(index= names)
print(by_stock.round(2))

by_stock.plot(kind= "bar", figsize=(10,5), rot=0, title= "Accuracy by Stock on 2022 to 2026 test months")
plt.axhline(0.5, color= "grey", linestyle= "--")
plt.ylabel("Share of months guessed correctly")
plt.xlabel("")
plt.show()

```

This step checks whether the results hold up for each luxury house, not just all four together. First, I used copy() to make test its own separate table. test was originally cut out of data, so adding new columns to it without copy() can cause a warning and might affect the original. Next, I made three new columns, one for the baseline, Model A and Model B. Each one compares that model's guess to what actually happened next month and marks it 1 if it was right and 0 if it was wrong. Then I grouped by stock and took the mean of those columns. Since each column is just 1s and 0s, the mean is the share of months each model got right for each stock. I used rename with the names dictionary from Step 8 to swap the tickers for brand names, and round(2) to keep the printed table clean.

