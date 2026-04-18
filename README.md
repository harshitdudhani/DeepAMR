# DeepAMR: Automatic Modulation Recognition using CLDNN

## Project Overview
**DeepAMR** is an advanced machine learning project aimed at Automatic Modulation Classification (AMC) for radio signals. The primary objective is to classify the modulation scheme of intercepted noisy radio signals using a **Convolutional Long Short-Term Memory Deep Neural Network (CLDNN)** architecture. 

The project specifically evaluates performance on the **RadioML2016.10a** dataset, aiming to achieve a high classification accuracy (exceeding 92%).

## Files and Directory Structure
- `main.py`: The core script containing the data pipeline, the CLDNN model definition, and the training/evaluation loop.
- `RML2016.10a_dict.pkl`: The raw RadioML2016.10a dataset containing complex baseband signal samples at varying Signal-to-Noise Ratios (SNRs).
- `confusion_matrix.png`: An output artifact generated post-evaluation, visually demonstrating the model's accuracy per modulation class.
- `amr_env/`: The Python virtual environment isolating the project dependencies.

---

## Technical Architecture

The core of the project relies on a hybrid deep learning model combining the strengths of Convolutional Neural Networks (CNNs) for spatial/local feature extraction and bidirectional LSTMs for temporal sequence learning.

### Model Pipeline (`main.py`)
1. **Hyperparameters & Classes**: 
   Targets 11 modulation schemes: `['8PSK', 'BPSK', 'QPSK', 'QAM16', 'QAM64', 'CPFSK', 'GFSK', 'PAM4', 'AM-DSB', 'AM-SSB', 'WBFM']`. The input signals are 128 samples long (`SAMPLE_LENGTH = 128`).
   
2. **Data Loader (`load_real_data`)**:
   Reads the `RML2016.10a_dict.pkl` file, flattens the dictionary mapping `(modulation_type, snr)` to raw sample data, and prepares it for ingestion. Label encoding and one-hot encoding are applied to targets. Dimension expansion prepares the data shape for Conv2D.

3. **CLDNN Architecture**:
   - **Stage 1 (Spatial Feature Extraction - CNN)**: 
     Four 2D Convolution layers applied sequentially (`64 -> 64 -> 128 -> 128` filters) with ReLU activation, accompanied by Dropout layers to prevent overfitting.
   - **Stage 2 (Reshaping)**: 
     Permuting and reshaping the CNN output mapping to a sequence-ready format `(Time_Steps, Features)` tailored for LSTM ingestion.
   - **Stage 3 (Temporal Sequence Learning - LSTM)**: 
     Two Bidirectional LSTM layers consisting of 128 units each. The backwards-and-forwards processing allows the network to capture complex time-series dependencies in the radio signals.
   - **Stage 4 (Feature Fusion & Classification - DNN)**:
     Fully connected Dense layers (`256 -> 128 -> 11`) scaling down the features, culminating in a `Softmax` activation function to output probabilities across the 11 target modulation classes.

4. **Training Loop**:
   - Uses the `Adam` optimizer (lr=0.001) and `categorical_crossentropy` loss.
   - Dynamically manages training through advanced callbacks: 
     - **EarlyStopping**: Halts training if validation accuracy plateaus for 5 epochs.
     - **ReduceLROnPlateau**: Decays learning rate by half if the validation loss stagnates, ensuring optimal convergence.

5. **Evaluation**:
   Generates test accuracy metrics and utilizes `seaborn` and `matplotlib` to render a detailed confusion matrix (`confusion_matrix.png`), crucial for analyzing inter-class confusion (e.g., distinguishing QAM16 vs QAM64).

---

## Environment Setup
The project relies on a virtual environment (`amr_env`).
Key libraries utilized include:
- `tensorflow` (Keras backend)
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `pickle`

*(Note: Ensure your environment matches these requirements if replicating from scratch).*

## Future Improvements & Benchmarks
- The codebase indicates previous goals and iterative enhancements such as increasing the number of Conv layers and moving to a Bidirectional LSTM approach.
- Future work may involve SNR-specific training filtering (e.g., subsetting data to `SNR >= 10`), tweaking filter dimensions, or running on larger baseline variants like `RadioML2016.10b` or `RadioML2018.01A`.
