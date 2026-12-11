# 📧 Spam Mail Detection System

A Machine Learning-based web application that detects whether an email or text message is **Spam** or **Not Spam (Ham)** using Natural Language Processing (NLP) and Logistic Regression.

The project uses Flask to provide a simple web interface where users can enter a message and receive an instant prediction.

## 🚀 Features

- **Spam Detection:** Classifies messages as Spam or Not Spam.
- **Machine Learning:** Uses Logistic Regression for classification.
- **Text Processing:** Cleans text by converting it to lowercase and removing punctuation.
- **TF-IDF Vectorization:** Converts text into numerical features for machine learning.
- **Web Interface:** Built using Flask and HTML templates.
- **Model Persistence:** Saves the trained model and vectorizer using Pickle.
- **MLflow Integration:** Tracks model training experiments and accuracy metrics.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Flask | Web Framework |
| Pandas | Data Processing |
| Scikit-learn | Machine Learning |
| TF-IDF | Text Feature Extraction |
| Logistic Regression | Classification Algorithm |
| MLflow | Experiment Tracking |
| HTML | Frontend Interface |
| Pickle | Model Serialization |

## 📂 Project Structure

```text
spam-mail/
│
├── dags/                  # Workflow/DAG files
│
├── model/
│   ├── spam_model.pkl     # Trained ML model
│   └── vectorizer.pkl     # Saved TF-IDF vectorizer
│
├── templates/
│   └── index.html         # Web application interface
│
├── app.py                 # Flask application
├── train.py               # Model training with MLflow
├── teain.py               # Additional training script
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

**Note:** The training scripts expect a dataset at `data/Maildata.csv`. Make sure this file is available before training.

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Kundankumar9767/spam-mail.git
```

### 2. Navigate to the Project Directory

```bash
cd spam-mail
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## 📊 Model Training

The project uses a Logistic Regression classifier trained on email message data.

The training pipeline includes:

1. Loading the email dataset.
2. Cleaning and preprocessing text.
3. Converting spam and ham labels into numerical values.
4. Splitting the dataset into training and testing sets (80:20).
5. Applying TF-IDF vectorization.
6. Training the Logistic Regression model.
7. Evaluating model accuracy.
8. Saving the trained model and vectorizer.
9. Logging training metrics using MLflow.

Run the training script:

```bash
python train.py
```

The trained model and vectorizer are saved in the `model/` directory.

## ▶️ Run the Application

After training the model, start the Flask application:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

Enter an email or message into the input field and submit it to get the prediction.

### Example

**Input:**
```text
Congratulations! You have won a free prize.
Click here to claim your reward.
```

**Expected Output:**
```text
Spam
```

**Input:**
```text
Hey, are we meeting tomorrow?
```

**Expected Output:**
```text
Not Spam
```

*Note: Actual predictions depend on the trained model.*

## 📈 MLflow Experiment Tracking

The project uses MLflow to track machine learning experiments.

The experiment is named:

```text
spam_detection
```

The training script logs:

- Model accuracy
- Trained Scikit-learn model

To launch the MLflow tracking interface, run:

```bash
mlflow ui
```

Then open:

```text
http://127.0.0.1:5000
```

Use a different port for MLflow if the Flask application is already running on port 5000:

```bash
mlflow ui --port 5001
```

Visit `http://127.0.0.1:5001` to view experiment results.

## 📦 Dependencies

The project uses the following Python libraries:

- Flask
- Pandas
- Scikit-learn
- MLflow

Install all dependencies using:

```bash
pip install -r requirements.txt
```

## 🔮 Future Improvements

- Improve model performance using advanced NLP techniques.
- Add a confusion matrix and classification report.
- Support bulk email classification.
- Deploy the application to a cloud platform.
- Add more machine learning algorithms for comparison.
- Improve the user interface and user experience.

## 👨‍💻 Author

**Kundan Kumar**

GitHub: [@Kundankumar9767](https://github.com/Kundankumar9767)

## 📄 License

This project is available for educational and learning purposes. Add a formal license file if you intend to distribute it under a specific open-source license.

---

⭐ If you find this project useful, consider giving the repository a star!
