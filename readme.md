# The Devil Wears Volatility: When Wall Street gets shaky, does luxury fashion feel it next?


## Introduction

I’ve always loved fashion, especially designer fashion, so this project
started with a question I’ve wondered about for a while. Could a site
like Nordstrom.com tell, from how a customer clicks and navigates,
roughly how much they’re going to spend? That turned out to be a tougher
question than it sounds. Online window shopping is incredible. Most
visits end with nothing in the cart, so a model could look “accurate”
just by guessing \$0 every time. The bigger wall was data. No luxury
retailer makes its customers’ browsing and spending data public, and for
good reason. So I pivoted to something more financial, and kept the
fashion. Luxury houses like LVMH, Hermès, Kering (Gucci) and Richemont
(Cartier) are publicly traded, and their stock prices reflect how the
world feels about luxury spending. That led me to the question this
project answers; when Wall Street gets nervous, do luxury fashion stocks
feel it the following month? To find out, I measured how volatile each
luxury stock was month to month and tested whether market and economic
signals like the VIX, consumer sentiment, interest rates and the
euro/dollar exchange rate can warn of a rough month ahead.

For a walkthrough explanation of my code, see the [Code
Walkthrough](code_walkthrough.md)

## Data

Importing pandas as well as yahoo finance

``` python
import yfinance as yf 
import pandas as pd
```

Tickers is the variable set for the 4 designer stocks I am focusing on.
I set range to 2010-2026, auto-adjust = true to ensure that it fixes
stock splits and dividends(stock worth \$200 then company splits share
into two- looks like money was lost), “close” pulls only the closing
price.

``` python
tickers= ["MC.PA", "RMS.PA", "KER.PA", "CFR.SW"]
prices= yf.download(tickers, start= "2010-01-01", end="2026-11-01", auto_adjust= True)["Close"]
prices.to_csv("data/luxury_prices.csv")
```

    [                       0%                       ]
    [**********************50%                       ]  2 of 4 completed
    [**********************50%                       ]  2 of 4 completed
    [*********************100%***********************]  4 of 4 completed

Used the data provided from the St.Louis FED and iterated through the
for loop to save and download the individual data series as its own CSV.
The four data series are: “VIXCLS” (fear index), “UMCSENT” (consumer
sentiment), “DGS10” (10 year treasury interest rate), and “DEXUSEU”
(euro/dollar exchange rate). I decided to use these four metrics because
they serve as indicators for if next month will be turbulent. The data
series vary in frequency, some being monthly while others being daily
which is why I converted everything to monthly.

``` python
fred_ids= ["VIXCLS", "UMCSENT", "DGS10", "DEXUSEU"]
for f in fred_ids:
    df= pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={f}")
    df.to_csv(f"data/{f}.csv", index= False)

print(prices.shape)
print(prices.head())
print(pd.read_csv("data/VIXCLS.csv").head())
```

    (4307, 4)
    Ticker         CFR.SW     KER.PA      MC.PA     RMS.PA
    Date                                                  
    2010-01-04  25.221951  53.047516  56.265984  77.528687
    2010-01-05  25.349689  52.273315  56.001461  77.942795
    2010-01-06  25.527115  51.633236  56.544792  77.652939
    2010-01-07  25.740013  51.791729  57.188267  76.766762
    2010-01-08  25.881954  53.437660  57.960396  78.307205
      observation_date  VIXCLS
    0       1990-01-02   17.24
    1       1990-01-03   18.19
    2       1990-01-04   19.22
    3       1990-01-05   20.11
    4       1990-01-08   20.26

## Methods

To capture daily returns, I began with converting the daily stock prices
to monthly volatility, which is the measure later used to define
turbulence. I used ffill to fill in holiday gaps in the market because
Paris and Zurich’s markets close on differing holidays. I turned prices
to percent change to show the daily return of the stock. I grouped days
by month and used the standard deviation measure to show how much the
returns varied.

``` python
prices= pd.read_csv("data/luxury_prices.csv", index_col= 0, parse_dates= True)
prices= prices.ffill()
returns= prices.pct_change()
vol= returns.groupby(returns.index.to_period("M")).std()

print(vol.shape)
vol.head()
```

    (202, 4)

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|         | CFR.SW   | KER.PA   | MC.PA    | RMS.PA   |
|---------|----------|----------|----------|----------|
| Date    |          |          |          |          |
| 2010-01 | 0.017479 | 0.015436 | 0.014708 | 0.010400 |
| 2010-02 | 0.016483 | 0.015331 | 0.019774 | 0.013795 |
| 2010-03 | 0.013809 | 0.010709 | 0.012273 | 0.010488 |
| 2010-04 | 0.020070 | 0.016548 | 0.020666 | 0.011948 |
| 2010-05 | 0.031166 | 0.025481 | 0.032700 | 0.020053 |

</div>

To align the indicators with the monthly schedule of stock volatility, I
used a for loop to place each signal on the same frequency. The
indicators were combined side by side into one table and trimmed to
January 2010 through October 2026 to match the stock data.

``` python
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

    (202, 4)
    VIXCLS     0
    UMCSENT    0
    DGS10      0
    DEXUSEU    0
    dtype: int64

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                  | VIXCLS    | UMCSENT | DGS10    | DEXUSEU  |
|------------------|-----------|---------|----------|----------|
| observation_date |           |         |          |          |
| 2026-06          | 17.906818 | 49.5    | 4.470476 | 1.151629 |
| 2026-07          | 17.090870 | 55.2    | 4.599545 | 1.142273 |
| 2026-08          | 15.229524 | 51.7    | 4.684286 | 1.159362 |
| 2026-09          | 15.775455 | 48.1    | 4.989048 | 1.150481 |
| 2026-10          | 16.895909 | 48.0    | 5.130952 | 1.119767 |

</div>

The purpose of this was to determine which months proved to be volatile
for each stock and build a model to showcase if the volatility will
impact next month’s turbulence. By reshaping the data, each stock became
its own row in a given month. A month is classified as “turbulent” if
it’s above its median volatility. I was focused on one month ahead and
by using shift(-1) I was able to give each row next month’s turbulent
flag.

``` python
vol_long= vol.reset_index().melt(id_vars= "Date", var_name= "stock", value_name= "vol")

vol_long["median_vol"]= vol_long.groupby("stock")["vol"].transform("median")

vol_long["turbulent"]= (vol_long["vol"] > vol_long["median_vol"]).astype(int)

vol_long= vol_long.sort_values(["stock", "Date"])
vol_long["turbulent_next"]= vol_long.groupby("stock")["turbulent"].shift(-1)
```

To combine everything under one roof, the columns were renamed so both
tables shared a date key and could be merged on it. The last month was
dropped due to not being able to predict the next month because the data
ends in October 2026.

``` python
macro= macro.reset_index().rename(columns= {"observation_date": "Date"})
data= pd.merge(vol_long,macro, on= "Date")

data= data.dropna()
print(data.shape)
print(data["turbulent_next"].mean())
data.head()
```

    (804, 10)
    0.5012437810945274

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Date | stock | vol | median_vol | turbulent | turbulent_next | VIXCLS | UMCSENT | DGS10 | DEXUSEU |
|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 2010-01 | CFR.SW | 0.017479 | 0.016498 | 1 | 0.0 | 20.643158 | 74.4 | 3.733158 | 1.426574 |
| 1 | 2010-02 | CFR.SW | 0.016483 | 0.016498 | 0 | 0.0 | 22.540000 | 73.6 | 3.691053 | 1.367995 |
| 2 | 2010-03 | CFR.SW | 0.013809 | 0.016498 | 0 | 1.0 | 17.767391 | 73.6 | 3.727391 | 1.357004 |
| 3 | 2010-04 | CFR.SW | 0.020070 | 0.016498 | 1 | 1.0 | 17.424286 | 72.2 | 3.846818 | 1.341682 |
| 4 | 2010-05 | CFR.SW | 0.031166 | 0.016498 | 1 | 1.0 | 31.929500 | 73.6 | 3.420000 | 1.256315 |

</div>

## Results

This chart shows how each luxury stock’s monthly volatility changed from
2010 to 2026.

``` python
import matplotlib.pyplot as plt

names= {"MC.PA": "LVMH", "RMS.PA": "Hermes", "KER.PA": "Kering", "CFR.SW": "Richemont"}

vol.rename(columns= names).plot(figsize=(10,5), title= "Monthly Volatility of Luxury Stocks (2010-2026)")
plt.ylabel("Typical daily move (STD of daily returns)")
plt.xlabel("Month")
plt.show()
```

![](readme_files/figure-commonmark/cell-9-output-1.png)

In March 2020, all four of the luxury stocks’ volatility spiked in
unison; this spike was due to COVID. A similar occurence is seen in May
2010 with all luxury stocks’ volatility increasing, due to economic
crises: European debt crisis and U.S Flash Crash. In October 2010,
focusing exclusviely on Hermes there is a surge in the volatility which
coincides with LVMH taking a 14% stake in Hermes. The occurences in
March 2020 and May 2010 saw an increase in volatility across the board
while the instance in October 2010 was company specific volatility with
Hermes.

This table checks whether the month before a turbulent month differs
from the month before a calm one. The signals are averaged separately
for those two groups, calm and turbulent.

``` python
signals= ["vol", "VIXCLS", "UMCSENT", "DGS10", "DEXUSEU"]
data.groupby("turbulent_next")[signals].mean()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                | vol      | VIXCLS   | UMCSENT   | DGS10    | DEXUSEU  |
|----------------|----------|----------|-----------|----------|----------|
| turbulent_next |          |          |           |          |          |
| 0.0            | 0.014681 | 16.52698 | 82.021197 | 2.619682 | 1.201101 |
| 1.0            | 0.018943 | 20.24306 | 74.100993 | 2.770898 | 1.169590 |

</div>

Before a turbulent month, the VIXCLS average was 20.24 in comparison to
an average of 16.53 before a calm month, and consumer sentiment averaged
74.1 before a turbulent month compared to 82.02 before a calm month.
More simply put, this indicates that before a turbulent month, Wall
Street is more fearful and consumers feel gloomier about the economy. It
is a pattern that shows before turbulent months and the model tests
whether the signals predict turbulence.

This chart focuses on the two main signals, VIXCLS and UMCSENT and puts
them into bar charts side by side.

``` python
means= data.groupby("turbulent_next")[["VIXCLS", "UMCSENT"]].mean()
means.index= ["Before a calm month", "Before a turbulent month"]

means.plot(kind= "bar", subplots= True, layout=(1,2), figsize=(10,4), rot= 0, legend= False, title= ["VIX (fear index)", "Consumer Sentiment"])
plt.tight_layout()
plt.show()
```

![](readme_files/figure-commonmark/cell-11-output-1.png)

As seen in the chart, the VIX bar is higher before a turbulent month and
the consumer sentiment is lower. What this means is that fear goes up
and confidence goes down before turbulent months.

I test whether signals can actually predict turbulence. The model is
trained 2010 through 2021 and tested on 2022 through 2026. Due to this
the model learns from the prior years and is tested on years it hasn’t
seen. I compared three models: baseline, model A, and model B. Baseline
assumes that next month will look the same as this month. Model A uses
only volatility. Model B uses volatility as well as incorporating the
four signals.

``` python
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

    Baseline (same as this month): 0.583
    Model A (volatility only): 0.553
    Model B (volatility + signals): 0.623

The baseline model was correct 58.3% of the time. Model A was correct
55.3% of the time. Model B was correct 62.3% of the time. Model B
outperformed the baseline and Model A. What this shows me is that Wall
Street and the additional indicators add value to the model outside of
looking at solely volatility. Model B has an advantage of 4 points but
when you break it down over 228 months it equates to 9 more months
predicted correctly.

This chart puts three accuracy scores side by side.

``` python
results= pd.Series({"Baseline": baseline, "Model A": acc_a, "Model B": acc_b})
results.plot(kind= "bar", figsize=(7,4), rot=0, title= "Accuracy on 2022 to 2026 test months")
plt.axhline(0.5, color= "gray", linestyle= "--")
plt.ylim(0.4, 0.7)
plt.ylabel("Share of months guessed right")
plt.show()
```

![](readme_files/figure-commonmark/cell-13-output-1.png)

When looking at the visual Model B is the only one that comes in above
the baseline. The dashed line across the bar chart is set at 50% success
rate. I started the y-axis at 40% to make the differences easier to see,
though this makes the gaps look bigger than they are.

To determine which indicators were influential, I pulled the weight of
each from Model B

``` python
coefs= pd.Series(model_b.coef_[0], index= signals)
coefs.sort_values()
```

    DEXUSEU   -1.576039
    DGS10     -0.042241
    UMCSENT   -0.018322
    VIXCLS     0.048678
    vol_pct    0.898818
    dtype: float64

When disecting the output, a positive weight points toward a turbulent
month while a negative weight points toward a calm month. Volatility had
a positive weight, meaning a more volatile month points toward a
turbulent month next. VIXCLS had a positive weight which points towards
more fear equaling turbulence. Consumer sentiment had a negative weight
meaning lower confidence points toward turbulence. This output is
focused on direction and less on size due to comparing varying units of
measure.

I wanted to see if the results hold up for each luxury house, so I broke
the accuracy out by stock.

``` python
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

               Baseline  Model A  Model B
    stock                                
    Richemont      0.51     0.49     0.60
    Kering         0.65     0.61     0.72
    LVMH           0.60     0.54     0.54
    Hermes         0.58     0.56     0.63

![](readme_files/figure-commonmark/cell-15-output-2.png)

When breaking down each stock, Model B outperformed the baseline for 3
out of 4 luxury houses. Richemont was 0.60 with Model B and 0.51 with
the baseline, Kering was 0.72 with Model B and 0.65 with the baseline,
and Hermes was 0.63 with Model B versus 0.58 with the baseline. The one
exception to this was LVMH, LVMH was 0.54 for Model B and 0.6 for the
baseline. My opinion is that this may be due to the diversity of LVMH’s
product offering so how one signal effects one aspect may not effect
another aspect of their businss. Model A came below the baseline for all
four luxury houses.

## Discussion

So, when Wall Street gets nervous, does luxury fashion feel it the next
month? The long and the short of it is yes, but only to a point.

In the month before things got turbulent, the VIX was running higher and
consumer sentiment was dipping. Simply put, Wall Street and Main Street
were both showing signs of worry before the turbulence actually showed
up. Model B, which used those signals along with volatility, was the
only model that beat the baseline, 62.3% vs. 58.3%. That is a real
advantage, but when looking at the bigger picture that is only a
difference of predicting 9 more months correctly out of a total of
approximately 228 stock months predicted.

The results held up when I looked at each luxury house individually,
too, not just all four together. Model B beat the baseline for
Richemont, Kering and Hermes, but not LVMH. My educated guess is that
LVMH’s portfolio is so diversified that it just doesn’t react to
market-wide signals the way the others, with less diversified
portfolios, do.

The chart also reminded me that not every volatile month is driven by
the broader market. For example, in May 2010 and March 2020, all four
stocks spiked together; but in October 2010, Hermes spiked all on its
own when LVMH revealed its stake in the company. No Wall Street signal
was going to see that coming, and that’s just a natural limitation of
the model.

To be totally transparent, there were some limitations with my model.
Firstly, the median I used to define a turbulent month was calculated
across all the years, test years included, so the model got a little
sneak peek at the future. Secondly, Model A used one cutoff for all four
stocks, even though each luxury house has its own normal level of
volatility, which is likely why it lost to the baseline. Thirdly, this
is one test period and four stocks, so I wouldn’t bet the house on these
results.

If I kept building on this, I’d compare each stock’s volatility to its
own usual level, put all the signals on the same scale so their weights
can be compared head to head, bring in more luxury stocks, and test the
model across several time periods.

At the end of the day, this project let me combine two things I love,
fashion and finance. Additionally, it taught me something worth
remembering; even with real data and honest testing, markets are hard to
predict, and a small, honest edge is still worth something. If it were
easy to predict markets, everyone would do it and everyone would have a
much higher net worth.
