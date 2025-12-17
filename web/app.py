from flask import Flask, render_template, request, jsonify
import numpy as np
import torch
import torch.nn as nn
import os

app = Flask(__name__)

# --- Configurations ---
MODEL_PATH = "rf_model.pth"
NUM_DEVICES = 5
SAMPLES_PER_FRAME = 128

# --- Model Arch (Must match training) ---
class DeviceClassifier(nn.Module):
    def __init__(self, num_classes):
        super(DeviceClassifier, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (SAMPLES_PER_FRAME // 4), 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# --- Helper: Signal Generation ---
# Using fixed seed in init to ensure device profiles match "training" time 
# if we were using a fixed map. Since we use random profiles in training that aren't saved (simplified demo),
# we must ensure this generator maps roughly to what model learned or just act as a "simulation".
# Ideally we load profiles. For this demo, we assume the model generalizes or we use same seed.
np.random.seed(42)  
device_profiles = {}
for i in range(NUM_DEVICES):
    device_profiles[i] = {
        'cfo': np.random.normal(0, 0.001), 
        'gain_imbalance': np.random.normal(1.0, 0.05),
        'phase_imbalance': np.random.normal(0, 0.05)
    }

def generate_signal_for_device(dev_id, snr_db=20):
    # Base Signal
    data = np.random.randint(0, 4, SAMPLES_PER_FRAME)
    phase = (data * np.pi / 2) + (np.pi / 4)
    signal = np.exp(1j * phase)
    
    # Impairments
    t = np.arange(len(signal))
    params = device_profiles[dev_id]
    
    # CFO
    signal = signal * np.exp(1j * 2 * np.pi * params['cfo'] * t)
    
    # IQ Imbalance
    g = params['gain_imbalance']
    phi = params['phase_imbalance']
    I = np.real(signal)
    Q = np.imag(signal)
    Q_imb = g * (Q * np.cos(phi) - I * np.sin(phi))
    I_imb = I
    signal_impaired = I_imb + 1j * Q_imb
    
    # AWGN
    signal_power = np.mean(np.abs(signal_impaired)**2)
    sigma2 = signal_power * (10 ** (-snr_db / 10))
    noise = np.sqrt(sigma2 / 2) * (np.random.randn(len(signal)) + 1j * np.random.randn(len(signal)))
    
    final_sig = signal_impaired + noise
    return final_sig

# --- Load Model ---
model = DeviceClassifier(NUM_DEVICES)
# We expect model.pth to be in the folder above or current. 
# Depending on where we run app.py. Let's assume we run from 'iet' dir or 'web' dir.
# Ideally full path.
model_path_full = os.path.join(os.path.dirname(os.path.dirname(__file__)), MODEL_PATH)
if os.path.exists(model_path_full):
    model.load_state_dict(torch.load(model_path_full))
    model.eval()
    print("Model loaded successfully.")
else:
    print(f"WARNING: Model not found at {model_path_full}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    true_dev_id = int(data.get('device_id', 0))
    snr = float(data.get('snr', 20))
    
    # Generate syntax signal
    signal = generate_signal_for_device(true_dev_id, snr)
    
    # Prepare for model
    # (samples, 2) -> (1, 2, samples)
    x = np.stack([np.real(signal), np.imag(signal)], axis=0) # (2, 128)
    x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0) # (1, 2, 128)
    
    # Inference
    with torch.no_grad():
        outputs = model(x_tensor)
        probs = torch.softmax(outputs, dim=1).numpy()[0]
        pred_id = int(np.argmax(probs))
    
    # Return data for viz
    return jsonify({
        'true_id': true_dev_id,
        'predicted_id': pred_id,
        'confidence': float(probs[pred_id]),
        'probabilities': probs.tolist(),
        'signal_i': np.real(signal).tolist(),
        'signal_q': np.imag(signal).tolist() 
    })

if __name__ == '__main__':
    import webbrowser
    webbrowser.open('http://127.0.0.1:5000')
    app.run(debug=True, port=5000)
