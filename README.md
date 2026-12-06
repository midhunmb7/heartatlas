# HeartAtlas

HeartAtlas is a Streamlit app for exploring heart disease data and testing a machine learning model. Enter a sample’s measurements, see the model’s prediction, and explore the data used to train it.

**[Launch the live HeartAtlas app](https://heartatlas-gnejhmkzwkcpgedpcab3yd.streamlit.app/)**

## Try it

1. Open the live app and select **Prediction**.
2. Enter the measurements for a sample record, such as age, resting blood pressure, cholesterol, and maximum heart rate.
3. Generate a prediction, then open **Model Performance** to see how the classifier performed on held-out test records.

## Explore the data

- **Data Explorer** — Browse the original and cleaned records, apply filters, and download your selection as a CSV.
- **Insights** — Explore patterns in the dataset through interactive charts.
- **Prediction** — See how the trained model classifies a sample based on its measurements.
- **Model Performance** — Review the classifier’s results on the test set.

## How the model works

The training notebook, `heart.ipynb`, separates the `target` column from the 13 input features. It uses 80% of the records for training and 20% for testing, with `random_state=42` to make the split reproducible.

The notebook fits a `StandardScaler` on the training data. This matters for **K-Nearest Neighbors (KNN)** because the model compares records by distance, and features such as age and cholesterol use different scales. The classifier predicts a sample’s class by taking a vote among its five nearest training records.

The Streamlit app runs the notebook and caches the trained model and scaler. Each new sample goes through the same scaling step before prediction.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface, charts, and prediction form |
| `heart.ipynb` | Data preparation, model training, and evaluation |
| `heart.csv` | Dataset used by the notebook |
| `requirements.txt` | Python packages required to run the app |
| `.streamlit/config.toml` | Streamlit theme settings |

## Run locally

Clone the repository and open the project folder:

```bash
git clone https://github.com/midhunmb7/heartatlas.git
cd heartatlas
```

Install the dependencies and start the app:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, if your Python command is `py`, use `py -m` in place of `python -m` in both commands.

## Intended use

HeartAtlas is an educational machine learning project. A prediction reflects patterns learned from this dataset and should not be used for diagnosis or treatment decisions.
