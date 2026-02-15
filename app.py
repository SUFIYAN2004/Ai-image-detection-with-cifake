import io
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
model = tf.keras.models.load_model('cifake_best_model.h5')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    img = Image.open(io.BytesIO(file.read())).convert("RGB").resize((32, 32))
    img_array = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)
    
    prediction = model.predict(img_array, verbose=0)[0][0]
    is_ai = bool(prediction < 0.5)
    conf = (1 - prediction) if is_ai else prediction
    
    return jsonify({
        'label': 'AI GENERATED' if is_ai else 'HUMAN / REAL',
        'confidence': f"{conf * 100:.2f}%",
        'is_ai': is_ai
    })

if __name__ == '__main__':
    app.run(debug=True)