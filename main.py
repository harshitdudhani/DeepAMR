import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import pickle

# 1. Hyperparameters & Settings
# Updated classes to match RadioML2016.10a dataset specification
CLASSES = ['8PSK', 'BPSK', 'QPSK', 'QAM16', 'QAM64', 'CPFSK', 'GFSK', 'PAM4', 'AM-DSB', 'AM-SSB', 'WBFM']
N_CLASSES = len(CLASSES)
SAMPLE_LENGTH = 128 

# 2. Synthetic Data Generator 
def load_real_data(filepath):
    # Load the pickle file
    with open(filepath, 'rb') as f:
        # For Python 3, use latin1 encoding for these legacy files
        data = pickle.load(f, encoding='latin1')
    
    X = []
    lbl = []
    
    # The dataset is a dictionary: {(mod_type, SNR): samples}
    for mod, snr in data.keys():
        # You can filter by SNR here if you only want high-quality signals
        # e.g., if snr >= 10:
        X.append(data[(mod, snr)])
        for i in range(data[(mod, snr)].shape[0]):
            lbl.append(mod)
            
    X = np.vstack(X)
    # Convert labels to integers
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(lbl)
    
    # Reshape for your Conv2D layer: (samples, 2, 128, 1)
    X = np.expand_dims(X, axis=-1)
    y_onehot = tf.keras.utils.to_categorical(y, num_classes=len(np.unique(y)))
    
    return X, y_onehot, le.classes_

# 3. Hybrid CLDNN Model Architecture
def build_cldnn_model(input_shape):
    inputs = layers.Input(shape=input_shape)
    
    # Stage 1: Spatial Feature Extraction (CNN) - Upgraded to 4 Conv Layers
    x = layers.Conv2D(64, (1, 3), padding='same', activation='relu')(inputs)
    x = layers.Conv2D(64, (2, 3), padding='same', activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Conv2D(128, (1, 3), padding='same', activation='relu')(x)
    x = layers.Conv2D(128, (2, 3), padding='same', activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    
    # Stage 2: Reshape for LSTM
    # Permute to make time dimension (128) first before reshaping
    x = layers.Permute((2, 1, 3))(x) 
    x = layers.Reshape((SAMPLE_LENGTH, -1))(x) 
    
    # Stage 3: Temporal Sequence Learning (LSTM) - Upgraded to 2 Bidirectional LSTMs
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=False))(x)
    
    # Stage 4: Feature Fusion and Classification (DNN)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(N_CLASSES, activation='softmax')(x) 
    
    return models.Model(inputs=inputs, outputs=outputs)

# 4. Training Pipeline
X_train, y_train = generate_dummy_data(8000)
X_test, y_test = generate_dummy_data(2000)

# Build and Compile
# Input shape now includes the channel dimension: (2, 128, 1)
model = build_cldnn_model((2, SAMPLE_LENGTH, 1))

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

print(model.summary())

# Start Training
print("\nStarting Training...")
# Callbacks for better training stability and reaching optimal accuracy
early_stopping = callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5)

history = model.fit(X_train, y_train, 
                    epochs=7, 
                    batch_size=128, 
                    validation_split=0.2,
                    callbacks=[early_stopping, reduce_lr])

# 5. Evaluation & Confusion Matrix
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nFinal Test Accuracy: {accuracy * 100:.2f}%")

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

conf_mtx = confusion_matrix(y_true_classes, y_pred_classes)

plt.figure(figsize=(12, 10))
sns.heatmap(conf_mtx, annot=True, fmt='d', xticklabels=CLASSES, yticklabels=CLASSES, cmap='Blues')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title(f'Modulation Recognition Confusion Matrix (Acc: {accuracy * 100:.2f}%)')
plt.savefig('confusion_matrix.png')
plt.close()