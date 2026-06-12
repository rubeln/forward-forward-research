import tensorflow as tf
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 1. Daten laden (California Housing Dataset)
print("Lade California House Dataset...")
data = fetch_california_housing()

# X: Features (Eingabedaten), y: Zielvariable (Hauspreise)
X, y = data.data, data.target

# 2. Daten aufteilen (Trainings- und Testdaten)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 3. Daten normalisieren (Wichtig für neuronale Netze)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Neuronales Netz definieren
# HINWEIS: Das California Dataset hat 8 Features. 
# Daher muss der erste Layer input_shape=(8,) sein, nicht (13,).
LAYER_SIZES = [8, 64, 32, 16, 1] 

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(LAYER_SIZES[0],)), # Input Layer (angepasst an 8 Features)
    tf.keras.layers.Dense(LAYER_SIZES[1], activation='relu'), # 64 Neuronen
    tf.keras.layers.Dense(LAYER_SIZES[2], activation='relu'), # 32 Neuronen
    tf.keras.layers.Dense(LAYER_SIZES[3], activation='relu'), # 16 Neuronen
    tf.keras.layers.Dense(LAYER_SIZES[4])                   # Output Layer (1 Preis)
])

# 5. Kompilieren des Modells mit ADAM Optimizer und MSE Loss
model.compile(
    optimizer='adam',
    loss='mean_squared_error', # MSE als Loss-Funktion
    metrics=['mse']            # MSE auch als Metrik tracken
)

# 6. Trainieren des Netzes (100 Epochen)
print("Starte Training...")
history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    validation_data=(X_test_scaled, y_test), # Validierung auf Testdaten
    verbose=1
)

# 7. Historie speichern und visualisieren (MSE von Train/Test)
train_loss = history.history['loss']
val_loss = history.history['val_loss']

# Speichern der Historie (z.B. als JSON oder Python-Objekt)
import json
history_dict = {
    "train_loss": train_loss,
    "val_loss": val_loss
}

# Speichern als JSON Datei (optional)
with open('neural_network_history.json', 'w') as f:
    json.dump(history_dict, f)

print("Historie wurde in 'neural_network_history.json' gespeichert.")

# Visualisierung der MSE-Entwicklung
plt.figure(figsize=(10, 6))
plt.plot(train_loss, label='Train MSE')
plt.plot(val_loss, label='Test (Validation) MSE')
plt.title('MSE Entwicklung über 100 Epochen')
plt.xlabel('Epoche')
plt.ylabel('MSE (Mean Squared Error)')
plt.legend()
plt.grid(True)
plt.savefig("results_california/Backprop_California.png")
plt.savefig("results_california/Backprop_California.pdf")
plt.show()

# Ausgabe der finalen Test-MSE
final_test_mse = history.history['val_loss'][-1]
print(f"Finale Test-MSE nach 100 Epochen: {final_test_mse:.4f}")
