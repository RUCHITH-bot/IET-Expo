import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import os

# --- Configuration ---
NUM_DEVICES = 5
SAMPLES_PER_FRAME = 128
NUM_TRAIN_FRAMES = 1000
MODEL_PATH = "rf_model.pth"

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
            x_sample = np.stack([np.real(impaired_sig), np.imag(impaired_sig)], axis=0) # (2, 128)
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

if __name__ == "__main__":
    print("Initializing training...")
    # FIXED DEVICE PROFILES (Important for consistent inference in web app)
    # in a real app these would be physical devices. Here we must save them or hardcode them 
    # so the web app uses the SAME profiles as training.
    # For simplicity, we re-generate them with a fixed seed inside the function or just save them.
    # Let's use fixed seed for everything.
    np.random.seed(42)
    torch.manual_seed(42)
    
    device_profiles = {}
    for i in range(NUM_DEVICES):
        device_profiles[i] = {
            'cfo': np.random.normal(0, 0.001), 
            'gain_imbalance': np.random.normal(1.0, 0.05),
            'phase_imbalance': np.random.normal(0, 0.05)
        }
    
    # Save profiles logic (optional, for now we will rely on seeded random gen in app too)
    
    X_train, y_train = generate_dataset(NUM_TRAIN_FRAMES, [10, 15, 20, 25, 30], device_profiles)
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    model = DeviceClassifier(NUM_DEVICES)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("Training model...")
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
        print(f"Epoch {epoch+1}: Loss {total_loss/len(train_loader):.4f}")
        
    print(f"Saving model to {MODEL_PATH}")
    torch.save(model.state_dict(), MODEL_PATH)
    print("Done.")
