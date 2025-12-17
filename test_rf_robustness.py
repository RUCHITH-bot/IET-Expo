import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report

# Set random seed
np.random.seed(42)
torch.manual_seed(42)

# --- Configuration ---
NUM_DEVICES = 5
SAMPLES_PER_FRAME = 128
NUM_TRAIN_FRAMES = 1000 # More frames for better training in test suite
NUM_TEST_FRAMES = 100

# --- Helper Functions ---
def generate_qpsk_signal(num_samples):
    data = np.random.randint(0, 4, num_samples)
    phase = (data * np.pi / 2) + (np.pi / 4)
    signal = np.exp(1j * phase)
    return signal

def apply_device_impairments(signal, device_params, snr_db=20):
    t = np.arange(len(signal))
    cfo = device_params.get('cfo', 0)
    signal = signal * np.exp(1j * 2 * np.pi * cfo * t)
    g = device_params.get('gain_imbalance', 1.0)
    phi = device_params.get('phase_imbalance', 0.0)
    I = np.real(signal)
    Q = np.imag(signal)
    Q_imb = g * (Q * np.cos(phi) - I * np.sin(phi))
    I_imb = I
    signal_impaired = I_imb + 1j * Q_imb
    signal_power = np.mean(np.abs(signal_impaired)**2)
    sigma2 = signal_power * (10 ** (-snr_db / 10))
    noise = np.sqrt(sigma2 / 2) * (np.random.randn(len(signal)) + 1j * np.random.randn(len(signal)))
    return signal_impaired + noise

def generate_dataset(num_frames, snr_list, device_profiles):
    X = []
    y = []
    for dev_id in range(NUM_DEVICES):
        for _ in range(num_frames):
            sig = generate_qpsk_signal(SAMPLES_PER_FRAME)
            snr = np.random.choice(snr_list)
            impaired_sig = apply_device_impairments(sig, device_profiles[dev_id], snr_db=snr)
            x_sample = np.stack([np.real(impaired_sig), np.imag(impaired_sig)], axis=0)
            X.append(x_sample)
            y.append(dev_id)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

# --- Model Definition ---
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

# --- Execution ---
print("=== RF Fingerprinting Advanced Test Suite ===")

# 1. Setup Devices
print("\n[Step 1] Initializing Device Profiles (Fingerprints)...")
device_profiles = {}
for i in range(NUM_DEVICES):
    device_profiles[i] = {
        'cfo': np.random.normal(0, 0.001), 
        'gain_imbalance': np.random.normal(1.0, 0.05),
        'phase_imbalance': np.random.normal(0, 0.05)
    }
    print(f"  Device {i}: CFO={device_profiles[i]['cfo']:.5f}")

# 2. Train Model (Baseline)
print("\n[Step 2] Training Baseline Model (SNR 10-30dB)...")
X_train, y_train = generate_dataset(NUM_TRAIN_FRAMES, [10, 20, 30], device_profiles)
train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

model = DeviceClassifier(NUM_DEVICES)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

model.train()
for epoch in range(15):
    total_loss = 0
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"  Epoch {epoch+1}/5 Loss: {total_loss/len(train_loader):.4f}")

# 3. Test Cases
print("\n[Step 3] Running Test Cases")

def evaluate_model(model, snr_value):
    X_test, y_test = generate_dataset(NUM_TEST_FRAMES, [snr_value], device_profiles)
    test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.numpy())
            all_labels.extend(labels.numpy())
    
    return all_labels, all_preds

# Test Case A: SNR Sweep
snr_levels = [30, 20, 10, 5, 0, -5]
print(f"\n  [Test Case A] robustness to Noise (SNR Sweep)")
print(f"  {'SNR (dB)':<10} | {'Accuracy':<10}")
print(f"  {'-'*10}-+-{'-'*10}")

for snr in snr_levels:
    labels, preds = evaluate_model(model, snr)
    acc = accuracy_score(labels, preds)
    print(f"  {snr:<10} | {acc*100:.2f}%")

# Test Case B: Per-Device Fairness (at nominal SNR)
print(f"\n  [Test Case B] Per-Device Performance (SNR=20dB)")
labels, preds = evaluate_model(model, 20)
print(classification_report(labels, preds, target_names=[f"Device {i}" for i in range(NUM_DEVICES)]))

print("\n=== Test Suite Complete ===")
