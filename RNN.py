import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time

# --- 1. CONFIGURACIÓN CRÍTICA DE MEMORIA ---
BATCH_SIZE = 32  
EPOCHS = 4
LEARNING_RATE = 0.001

# Parámetros específicos para la RNN
INPUT_SIZE = 28       # Cada fila de la imagen (28 píxeles) es una entrada
SEQUENCE_LENGTH = 28  # Hay 28 filas (28 pasos de tiempo)
HIDDEN_SIZE = 128     # El tamaño del estado oculto (debe ser pequeño)
NUM_LAYERS = 1        # Usaremos solo una capa de LSTM para ahorrar memoria

DEVICE = 'cpu'
if torch.cuda.is_available():
    DEVICE = 'cuda'
    
print(f"Dispositivo de entrenamiento seleccionado: {DEVICE}")

# --- 2. DEFINICIÓN DE LA ARQUITECTURA (LSTM) ---
class LSTMNet(nn.Module):
    def __init__(self):
        super(LSTMNet, self).__init__()
        
        # LSTM: Recibe la secuencia (28 pasos de 28 features), mantiene el estado oculto (128)
        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True # El batch size es la primera dimensión (N, L, H)
        )
        
        # Capa lineal final para clasificar la salida del último paso
        self.fc = nn.Linear(HIDDEN_SIZE, 10) # 10 clases de salida (dígitos 0-9)

    def forward(self, x):
        # La entrada (x) viene como (BATCH_SIZE, 1, 28, 28).
        # Para la LSTM, debe ser (BATCH_SIZE, SEQUENCE_LENGTH, INPUT_SIZE) -> (N, 28, 28)
        x = x.view(-1, SEQUENCE_LENGTH, INPUT_SIZE) 
        
        # Paso LSTM: output contiene la salida de cada paso; (hn, cn) contiene el estado final.
        # No necesitamos inicializar h0 y c0, PyTorch lo hace por nosotros (a ceros).
        lstm_out, (hn, cn) = self.lstm(x)
        
        # Solo usamos la salida del último paso de la secuencia (hn[0] o lstm_out[:,-1, :])
        # hn[0] es la salida del estado oculto de la última capa, lo pasamos a la capa densa.
        out = self.fc(hn[0]) 
        
        return nn.functional.log_softmax(out, dim=1)

# --- 3. FUNCIONES DE CARGA Y ENTRENAMIENTO (Mismas que antes) ---
def cargar_datos():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    return DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

def entrenar(model, device, train_loader, optimizer, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        
        loss = nn.functional.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        
        if batch_idx % 300 == 0:
            print(f'Época {epoch} | Lote {batch_idx}/{len(train_loader)} | Pérdida: {loss.item():.4f}')

# --- 4. EJECUCIÓN PRINCIPAL ---
if __name__ == '__main__':
    train_loader = cargar_datos()
    model = LSTMNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print("-" * 60)
    print("¡ADVERTENCIA! Si hay errores de memoria, el parámetro más importante a reducir es BATCH_SIZE.")
    print("-" * 60)
    
    start_time = time.time()
    for epoch in range(1, EPOCHS + 1):
        entrenar(model, DEVICE, train_loader, optimizer, epoch)

    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"\nEntrenamiento LSTM completado en {total_time:.2f} segundos en el dispositivo {DEVICE}.")