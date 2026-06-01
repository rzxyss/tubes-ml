from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load model (pipeline lengkap)
model = joblib.load("diabetes.pkl")

gender_options = {
    "Female": "Perempuan",
    "Male": "Laki-laki",
    "Other": "Lainnya"
}

smoking_options = {
    "No Info": "Tidak Diketahui",
    "current": "Perokok Aktif",
    "ever": "Pernah Merokok",
    "former": "Mantan Perokok",
    "never": "Tidak Pernah Merokok",
    "not current": "Tidak Merokok Saat Ini"
}

@app.route('/')
def home():
    return render_template(
        'index.html',
        gender_options=gender_options,
        smoking_options=smoking_options
    )

@app.route('/predict', methods=['POST'])
def predict():
    # Ambil data dari form
    gender = request.form['gender']
    age = float(request.form['age'])
    hypertension = int(request.form['hypertension'])
    heart_disease = int(request.form['heart_disease'])
    smoking_history = request.form['smoking_history']
    bmi = float(request.form['bmi'])
    hba1c = float(request.form['hba1c'])
    blood_glucose = float(request.form['blood_glucose'])

    # Buat DataFrame dengan urutan fitur yang benar
    input_data = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": blood_glucose
    }])

    try:
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]
        hasil = "POSITIF" if prediction == 1 else "NEGATIF"
        confidence = proba[1]*100 if prediction == 1 else proba[0]*100
        return render_template('index.html',
                               gender_options=gender_options,
                               smoking_options=smoking_options,
                               hasil=hasil,
                               confidence=f"{confidence:.1f}",
                               input_data={
                                   'gender': gender,
                                   'age': age,
                                   'hypertension': 'Ya' if hypertension else 'Tidak',
                                   'heart_disease': 'Ya' if heart_disease else 'Tidak',
                                   'smoking_history': smoking_history,
                                   'bmi': bmi,
                                   'hba1c': hba1c,
                                   'blood_glucose': blood_glucose
                               })
    except Exception as e:
        return render_template('index.html',
                               gender_options=gender_options,
                               smoking_options=smoking_options,
                               error=f"Terjadi kesalahan: {e}")

if __name__ == '__main__':
    app.run(debug=True)