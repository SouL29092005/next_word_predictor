import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

function App() {
  const [text, setText] = useState("The future belongs to");
  const [model, setModel] = useState("LSTM");
  const [topK, setTopK] = useState(5);
  const [predictions, setPredictions] = useState([]);
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/api/status")
      .then((response) => response.json())
      .then((data) => {
        setStatus(data);
        if (data.models?.length && !data.models.includes(model)) {
          setModel(data.models[0]);
        }
      })
      .catch(() => setStatus({ ready: false, error: "API is unavailable." }));
  }, []);

  async function predict(event) {
    event.preventDefault();
    setLoading(true);
    setError("");

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, model, top_k: topK }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Prediction failed.");
      setPredictions(data.predictions);
    } catch (requestError) {
      setError(requestError.message);
      setPredictions([]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="shell">
      <section className="panel">
        <header className="header">
          <div>
            <p className="eyebrow">Language model playground</p>
            <h1>Next Word Studio</h1>
          </div>
          <span className={`status ${status?.ready ? "online" : ""}`}>
            <i />
            {status?.ready ? "Model ready" : "Waiting for model"}
          </span>
        </header>

        <form onSubmit={predict}>
          <label htmlFor="prompt">Start with a phrase</label>
          <textarea
            id="prompt"
            value={text}
            onChange={(event) => setText(event.target.value)}
            placeholder="Type a sentence..."
            rows={5}
          />

          <div className="controls">
            <div className="field">
              <label htmlFor="model">Model</label>
              <select id="model" value={model} onChange={(event) => setModel(event.target.value)}>
                {(status?.models?.length ? status.models : ["SimpleRNN", "LSTM"]).map((name) => (
                  <option key={name} value={name}>{name}</option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="top-k">Predictions</label>
              <select id="top-k" value={topK} onChange={(event) => setTopK(Number(event.target.value))}>
                {[3, 5, 7, 10].map((count) => (
                  <option key={count} value={count}>{count} words</option>
                ))}
              </select>
            </div>
            <button type="submit" disabled={loading || !text.trim()}>
              {loading ? "Thinking..." : "Predict next word"}
              <span aria-hidden="true">→</span>
            </button>
          </div>
        </form>

        {error && <div className="alert">{error}</div>}

        {predictions.length > 0 && (
          <section className="results" aria-live="polite">
            <div className="result-heading">
              <p>Likely continuations</p>
              <span>{model}</span>
            </div>
            <div className="prediction-list">
              {predictions.map((prediction, index) => (
                <button
                  className="prediction"
                  type="button"
                  key={`${prediction.word}-${index}`}
                  onClick={() => setText(`${text.trim()} ${prediction.word}`)}
                >
                  <span className="rank">{index + 1}</span>
                  <strong>{prediction.word}</strong>
                  <span className="confidence">
                    {(prediction.confidence * 100).toFixed(1)}%
                  </span>
                  <span className="bar">
                    <i style={{ width: `${Math.max(prediction.confidence * 100, 3)}%` }} />
                  </span>
                </button>
              ))}
            </div>
          </section>
        )}
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
