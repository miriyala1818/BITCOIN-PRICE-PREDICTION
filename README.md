

## Streamlit dashboard

Live app: https://bitcoin-price-prediction-ppwdo3qt5qb95u5cht3lbq.streamlit.app/

Run the app locally with `python -m streamlit run app.py`. The dashboard fetches a live one-minute BTC quote on every page run, keeps price history when Wikipedia sentiment data is missing, and shows the quote timestamp and next-day forecast date in India Standard Time. Daily prices are cached for up to five minutes; use **Refresh market data** to clear that cache.
