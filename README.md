# Next Word Prediction

A SimpleRNN/LSTM next-word prediction project with a Flask API and React frontend.

## Train

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_model.py
```

The trainer supports both `quote_dataset.csv` and the existing `qoute_dataset.csv` filename.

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
