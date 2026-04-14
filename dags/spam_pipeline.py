from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import subprocess

def train_model():
    subprocess.run(["python3", "/path/to/train.py"])

def run_app():
    subprocess.run(["python3", "/path/to/app.py"])

default_args = {
    'owner': 'kundan',
    'start_date': datetime(2024, 1, 1),
}

dag = DAG(
    'spam_detection_pipeline',
    default_args=default_args,
    schedule_interval='@daily',
    catchup=False
)

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag
)

deploy_task = PythonOperator(
    task_id='run_app',
    python_callable=run_app,
    dag=dag
)

train_task >> deploy_task