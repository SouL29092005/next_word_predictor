# Next Word Prediction

A SimpleRNN/LSTM next-word prediction project with a Flask API and React frontend.

## Train

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_model.py
```

The trainer supports both `quote_dataset.csv` and the existing `qoute_dataset.csv` filename.

## Sample Training Output

The following output is from a training run using `qoute_dataset.csv`:

```text
Total quotes loaded: 3038
Dataset: qoute_dataset.csv
Vocabulary size: 8215
X shape: (86549, 20)
y shape: (86549,)

Training samples: 73566
Validation samples: 12983
```

### SimpleRNN

```text
Model: "SimpleRNN_model"
Embedding parameters: 410,750
MaskAwareSimpleRNN parameters: 22,912
Dense parameters: 1,059,735
Total parameters: 1,493,397
```

| Epoch | Accuracy | Loss | Validation Accuracy | Validation Loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0480 | 6.6853 | 0.0672 | 6.3273 |
| 2 | 0.0843 | 5.9412 | 0.0858 | 6.1736 |
| 3 | 0.1014 | 5.5912 | 0.0967 | 6.1631 |
| 4 | 0.1139 | 5.3216 | 0.1024 | 6.2103 |
| 5 | 0.1249 | 5.0938 | 0.1057 | 6.2709 |

```text
SimpleRNN Results:
Validation Loss: 6.163055896759033
Validation Accuracy: 0.09674189239740372
Model saved: simple_rnn_model.keras
```

### LSTM

```text
Model: "LSTM_model"
Embedding parameters: 410,750
MaskAwareLSTM parameters: 91,648
Dense parameters: 1,059,735
Total parameters: 1,562,133
```

| Epoch | Accuracy | Loss | Validation Accuracy | Validation Loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0419 | 6.7058 | 0.0552 | 6.4719 |
| 2 | 0.0713 | 6.1629 | 0.0817 | 6.3101 |
| 3 | 0.0883 | 5.9063 | 0.0890 | 6.2490 |
| 4 | 0.1000 | 5.7049 | 0.0945 | 6.2204 |
| 5 | 0.1100 | 5.5277 | 0.0989 | 6.2254 |
| 6 | 0.1182 | 5.3624 | 0.1035 | 6.2490 |

```text
LSTM Results:
Validation Loss: 6.220355987548828
Validation Accuracy: 0.09450820088386536
Model saved: lstm_model.keras
```

Both models trained successfully.

## Run the API

```powershell
.venv\Scripts\python.exe app.py
```

The API runs at `http://localhost:5000`.

## Run the React frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

To serve the built frontend from Flask:

```powershell
cd frontend
npm run build
cd ..
.venv\Scripts\python.exe app.py
```

Then open `http://localhost:5000`.
