# Project Overview

In this project, we'll predict the future price of Bitcoin.  We'll use historical data on the price of Bitcoin, along with data from Wikipedia about edits to the Bitcoin page.  We'll merge and combine this data, then use it to train a random forest model that will tell us if Bitcoin prices will increase or decrease tomorrow.  We'll then switch to an XGBoost model and better predictors to improve accuracy.

We'll develop a backtesting system and use a robust error metric so we can tell if the algorithm is performing well.

This project can be extended to other cryptocurrencies as well.

**Project Steps**

* Load in data
* Clean and merge data
* Create an initial machine learning model and estimate accuracy
* Switch to a more powerful model and improve our predictors


File overview:

* `prediction.ipynb` - a Jupyter notebook that contains the code to predict Bitcoin prices
* `sentimental.ipynb` - a Jupyter notebook that creates our Wikipedia edit dataset.
* `app.py` - a Streamlit dashboard for the latest directional forecast.

# Local Setup

## Installation

To follow this project, please install the following locally:

* JupyerLab
* Python 3.8+
* Python packages
    * pandas
    * yfinance
    * scikit-learn
    * xgboost
    * mwclient
    * transformers
    * torch


## Running

Open the notebooks in VS Code or Jupyter and select a Python kernel. Run the first setup cell in each notebook; it uses `%pip` to install dependencies into that notebook's active kernel.

Run `sentimental.ipynb` if you want to refresh the Wikipedia edit dataset. This step downloads the Bitcoin page's revision history and runs a sentiment model, so it can take a while. The included `wikipedia_edits.csv` is sufficient to run `prediction.ipynb` without refreshing sentiment data.

Run `prediction.ipynb` to download Bitcoin price history from Yahoo Finance, merge it with `wikipedia_edits.csv`, and train/backtest the models.

## Run the web app

Install the app dependencies and start Streamlit from this folder:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard downloads Bitcoin prices from Yahoo Finance and uses the included Wikipedia sentiment dataset. Use **Refresh market data** to clear its cached data and fetch a fresh forecast.

## Deploy to Streamlit Community Cloud

Push this project folder to a GitHub repository, then create a new app in Streamlit Community Cloud. Select the repository, branch, and `app.py` as the app file. Streamlit Cloud installs the packages from `requirements.txt` automatically.
