import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Set random seed
np.random.seed(42)
torch.manual_seed(42)

# Parameters
NUM_DEVICES = 5
SAMPLES_PER_FRAME = 128
NUM_FRAMES_PER_DEVICE = 100 

# 1. Data Gen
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

device_profiles = {}
for i in range(NUM_DEVICES):
    device_profiles[i] = {
        'cfo': np.random.normal(0, 0.001), 
        'gain_imbalance': np.random.normal(1.0, 0.05),
        'phase_imbalance': np.random.normal(0, 0.05)
    }

X = []
y = []
snr_range = [10, 15, 20, 25, 30]

print("Generating data...")
for dev_id in range(NUM_DEVICES):
    for _ in range(NUM_FRAMES_PER_DEVICE):
        sig = generate_qpsk_signal(SAMPLES_PER_FRAME)
        snr = np.random.choice(snr_range)
        impaired_sig = apply_device_impairments(sig, device_profiles[dev_id], snr_db=snr)
        x_sample = np.stack([np.real(impaired_sig), np.imag(impaired_sig)], axis=0) # (2, 128)
        X.append(x_sample)
        y.append(dev_id)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

# Create DataLoaders
train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))

BATCH_SIZE = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# 2. Model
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

model = DeviceClassifier(NUM_DEVICES)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 3. Train
print("Training...")
for epoch in range(2):
    model.train()
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

# 4. Eval
print("Evaluating...")
model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.numpy())
        all_labels.extend(labels.numpy())

acc = accuracy_score(all_labels, all_preds)
print(f"Test Accuracy: {acc*100:.2f}%")
print("Verification Complete.")
