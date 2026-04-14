from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    
    # Transform
    data = vectorizer.transform([message])
    
    # Predict
    prediction = model.predict(data)[0]
    
    result = "Spam" if prediction == 1 else "Not Spam"
    
    return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)