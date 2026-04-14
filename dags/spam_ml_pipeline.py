from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# -----------------------------
# Task 1: Load Data
# -----------------------------
def load_data():
    #df = pd.read_csv('/Users/kundankumar/Downloads/MLOps/spam-mail/data/maildata.csv') 
    df = pd.read_csv('/Users/kundankumar/Downloads/MLOps/spam-mail/data/spam.csv') # UPDATE PATH
    df.to_csv('/tmp/raw_data.csv', index=False)

# -----------------------------
# Task 2: Preprocess
# -----------------------------
def preprocess_data():
    df = pd.read_csv('/tmp/raw_data.csv')

    X = df['text']
    y = df['label']

    vectorizer = CountVectorizer()
    X_vec = vectorizer.fit_transform(X)

    pd.DataFrame(X_vec.toarray()).to_csv('/tmp/features.csv', index=False)
    pd.DataFrame(y).to_csv('/tmp/labels.csv', index=False)

# -----------------------------
# Task 3: Train Model
# -----------------------------
def train_model():
    X = pd.read_csv('/tmp/features.csv')
    y = pd.read_csv('/tmp/labels.csv')

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = MultinomialNB()
    model.fit(X_train, y_train.values.ravel())

    pd.DataFrame(X_test).to_csv('/tmp/X_test.csv', index=False)
    pd.DataFrame(y_test).to_csv('/tmp/y_test.csv', index=False)

    import joblib
    joblib.dump(model, '/tmp/model.pkl')

# -----------------------------
# Task 4: Evaluate
# -----------------------------
def evaluate_model():
    import joblib

    model = joblib.load('/tmp/model.pkl')
    X_test = pd.read_csv('/tmp/X_test.csv')
    y_test = pd.read_csv('/tmp/y_test.csv')

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"Model Accuracy: {acc}")

# -----------------------------
# DAG Definition
# -----------------------------
default_args = {
    'start_date': datetime(2024, 1, 1),
}

with DAG(
    dag_id='spam_ml_pipeline',
    schedule=None,  # manual trigger
    default_args=default_args,
    catchup=False
) as dag:

    t1 = PythonOperator(
        task_id='load_data',
        python_callable=load_data
    )

    t2 = PythonOperator(
        task_id='preprocess_data',
        python_callable=preprocess_data
    )

    t3 = PythonOperator(
        task_id='train_model',
        python_callable=train_model
    )

    t4 = PythonOperator(
        task_id='evaluate_model',
        python_callable=evaluate_model
    )

    # Task dependencies
    t1 >> t2 >> t3 >> t4