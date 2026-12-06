## System Architecture

The Bitcoin Price Prediction project follows a two-stage machine learning pipeline. The first stage extracts sentiment and activity information from Bitcoin's Wikipedia revision history. The second stage combines these features with historical Bitcoin market data to predict the next day's price direction.

```mermaid
flowchart TD
    subgraph A["1. Wikipedia Sentiment Pipeline"]
        A1["Bitcoin Wikipedia Page"] --> A2["mwclient: Fetch Revision History"]
        A2 --> A3["Extract Revision Dates and Comments"]
        A3 --> A4["Transformer Sentiment Analysis"]
        A4 --> A5["Daily Aggregation"]
        A5 --> A6["Calculate Edit Count and Sentiment Features"]
        A6 --> A7["30-Day Rolling Statistics"]
        A7 --> A8[("wikipedia_edits.csv")]
    end

    subgraph B["2. Bitcoin Market Data Pipeline"]
        B1["Yahoo Finance"] --> B2["yfinance: Download BTC-USD"]
        B2 --> B3["Historical OHLCV Data"]
        B3 --> B4["Data Cleaning and Date Processing"]
    end

    A8 --> C["Merge Wikipedia and Bitcoin Data by Date"]
    B4 --> C

    subgraph D["3. Machine Learning Pipeline"]
        C --> D1["Create Target Variable"]
        D1 --> D2["Predict Next-Day Price Direction"]
        D2 --> D3["Initial Feature Set"]
        D3 --> D4["Random Forest Baseline Model"]
        D4 --> D5["Baseline Evaluation"]
        D5 --> D6["Rolling-Window Feature Engineering"]
        D6 --> D7["XGBoost Classifier"]
    end

    subgraph E["4. Model Evaluation"]
        D7 --> E1["Walk-Forward Backtesting"]
        E1 --> E2["Calculate Precision and Other Metrics"]
        E2 --> E3["Compare Random Forest vs XGBoost"]
        E3 --> E4["Final UP / DOWN Prediction"]
    end
```

## 2. Detailed Workflow

### Stage 1: Wikipedia Data Collection

**Input:** Bitcoin Wikipedia revision history.

The project uses `mwclient` to access Wikipedia and retrieve revision information for the Bitcoin page.

For each revision, the pipeline collects information such as:
- Revision timestamp.
- Revision comment.
- Number of edits made.

The purpose is to capture changes in Wikipedia activity that may provide an additional signal about public interest in Bitcoin.

### Stage 2: Sentiment Analysis

The collected revision comments are passed through a pretrained sentiment-analysis pipeline using Hugging Face Transformers.

The model analyzes the text and generates sentiment information.

The resulting information is aggregated into daily features, including:

- `edit_count`: Number of Wikipedia edits on a particular day.
- `sentiment`: Daily aggregated sentiment score.
- `neg_sentiment`: Negative sentiment information.

The pipeline also calculates 30-day rolling statistics to capture recent trends instead of relying only on individual days.

**Output:** `wikipedia_edits.csv`

This CSV contains the daily Wikipedia activity and sentiment features used in the prediction notebook.

### Stage 3: Bitcoin Market Data Collection

**Input:** Yahoo Finance.

The project uses `yfinance` to retrieve historical Bitcoin data using the `BTC-USD` ticker.

The market dataset contains OHLCV information:

| Column | Meaning |
|---|---|
| Open | Opening price |
| High | Highest price |
| Low | Lowest price |
| Close | Closing price |
| Volume | Trading volume |

These values provide information about Bitcoin's historical market behaviour.

### Stage 4: Data Cleaning and Integration

The two datasets are combined using their date columns.

The datasets are:

1. Historical Bitcoin market data.
2. Wikipedia activity and sentiment data.

The objective is to create one dataset in which each date contains both market-related and sentiment-related information.

This allows the model to learn from both historical price behaviour and Wikipedia activity.

### Stage 5: Target Variable Creation

The project predicts whether Bitcoin's closing price will increase or decrease the following day.

The target is created using the next day's closing price.

Conceptually:

```python
next_day_close = btc["close"].shift(-1)

target = (next_day_close > btc["close"]).astype(int)
```

Target interpretation:

| Target | Meaning |
|---|---|
| 1 | Bitcoin price increases tomorrow |
| 0 | Bitcoin price does not increase tomorrow |

This makes the project a binary classification problem rather than a regression problem.

The model predicts the direction of the price movement, not the exact future price.

### Stage 6: Initial Machine Learning Model — Random Forest

The first model is a Random Forest classifier.

It uses the prepared features to predict whether Bitcoin will move upward or not.

Random Forest combines predictions from multiple decision trees to produce a final classification.

The initial model acts as a baseline.

Its performance is evaluated using classification metrics, particularly precision.

### Stage 7: Walk-Forward Backtesting

Since this is a time-series prediction problem, randomly shuffling the dataset is not appropriate.

Instead, the project uses a walk-forward backtesting approach.

The general process is:

1. Train the model using historical observations.
2. Predict the next testing period.
3. Move the testing window forward.
4. Expand the training dataset with newly available historical observations.
5. Retrain and evaluate the model.
6. Repeat the process.

The notebook configures the backtesting process using `start=1095` and `step=150`.

This approach evaluates the model in chronological order and helps prevent future observations from being used to train predictions about the past.

### Stage 8: Feature Engineering

After establishing the Random Forest baseline, additional features are created to capture patterns across different time horizons.

The project uses four rolling-window periods:

| Window | Purpose |
|---|---|
| 2 days | Very recent market and activity trends |
| 7 days | Weekly trends |
| 60 days | Medium-term trends |
| 365 days | Long-term trends |

Examples of engineered features include:

- Rolling price trends.
- Close-price ratios.
- Rolling averages of Wikipedia edit activity.
- Rolling sentiment-related statistics.

The project develops more than 20 features using these different time horizons.

The purpose is to help the model understand short-term as well as long-term patterns.

### Stage 9: XGBoost Classifier

The next step replaces the initial Random Forest approach with XGBoost.

XGBoost is a gradient-boosting algorithm that builds decision trees sequentially.

Each new tree attempts to improve the predictions made by the existing ensemble.

The model is used with the engineered features and evaluated through the same chronological backtesting approach.

The project uses XGBoost as the improved model after the initial Random Forest baseline.

### Stage 10: Final Model Evaluation

The models are evaluated using classification metrics.

The important metrics include:

- **Precision:** Among all the instances predicted as an upward movement, how many were actually upward movements?
- **Recall:** Among all actual upward movements, how many did the model correctly identify?
- **Accuracy:** Overall percentage of correct predictions.
- **F1-score:** Harmonic mean of precision and recall.

Precision is particularly relevant when evaluating the model's upward-direction predictions.

The project reports a directional precision of 52.8% for its improved XGBoost approach.

### Stage 11: Final Prediction

After training and evaluation, the model can use available historical market and Wikipedia features to predict the next day's direction.

The final output is a classification:

- **UP:** Predicted closing price is higher than today's closing price.
- **DOWN:** Predicted closing price is not higher than today's closing price.

The system therefore provides a directional prediction rather than an exact Bitcoin price forecast.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and preprocessing |
| yfinance | Historical Bitcoin market data |
| mwclient | Wikipedia revision-history extraction |
| Hugging Face Transformers | Sentiment analysis |
| Scikit-learn | Random Forest and model evaluation |
| XGBoost | Gradient-boosting classifier |
| Jupyter Notebook | Experimentation and model development |

## 4. Project Files

| File | Responsibility |
|---|---|
| `sentimental.ipynb` | Wikipedia data collection, sentiment analysis and feature aggregation |
| `prediction.ipynb` | Market-data processing, feature engineering, model training and evaluation |
| `wikipedia_edits.csv` | Generated daily Wikipedia activity and sentiment dataset |

## 5. Key Highlights

- Combined historical Bitcoin OHLCV data with Wikipedia activity and sentiment information.
- Processed a Wikipedia edit-activity dataset containing over 5,500 rows.
- Engineered more than 20 features using four rolling time horizons: 2, 7, 60 and 365 days.
- Implemented chronological walk-forward backtesting.
- Compared a Random Forest baseline against an improved XGBoost classifier.
- Reported 52.8% directional precision for the improved model.

## Streamlit dashboard

Live app: [Bitcoin trend forecast](https://bitcoin-price-prediction-ppwdo3qt5qb95u5cht3lbq.streamlit.app/)

Run the app locally with `python -m streamlit run app.py`. The dashboard fetches a live one-minute BTC quote on every page run, keeps price history when Wikipedia sentiment data is missing, and shows the quote timestamp and next-day forecast date in India Standard Time. Daily prices are cached for up to five minutes; use **Refresh market data** to clear that cache.
