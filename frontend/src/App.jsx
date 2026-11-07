import { useEffect, useState } from "react";
import { FALLBACK_BANNER, getDemoPatients, getSchema, predict } from "./api.js";

const box = { border: "1px solid #ccc", borderRadius: 6, padding: 12, marginTop: 12 };

export default function App() {
  const [schema, setSchema] = useState(null);
  const [demos, setDemos] = useState([]);
  const [values, setValues] = useState({});
  const [image, setImage] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    Promise.all([getSchema(), getDemoPatients()])
      .then(([s, d]) => {
        setSchema(s);
        setDemos(d.patients);
        setValues(Object.fromEntries(s.features.map((f) => [f.name, f.default])));
      })
      .catch((e) => setError(e.message));
  }, []);

  const banner = schema ? schema.banner : FALLBACK_BANNER;

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      setResult(await predict(values, image));
    } catch (e) {
      setError(e.message);
      setResult(null);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ fontFamily: "system-ui, sans-serif", maxWidth: 900, margin: "0 auto", padding: 16 }}>
      <div style={{ background: "#fff3cd", border: "1px solid #e0c36a", padding: 10, borderRadius: 6 }}>
        <strong>{banner}</strong>
      </div>
      <h1>Cardiometabolic risk prototype</h1>
      {error && <p style={{ color: "#b00020" }}>Error: {error}</p>}
      {!schema && !error && <p>Loading...</p>}

      {schema && (
        <>
          <div style={box}>
            <strong>Fictional demo patients: </strong>
            {demos.map((p) => (
              <button key={p.id} style={{ margin: 4 }} onClick={() => setValues(p.inputs)}>
                {p.name}
              </button>
            ))}
          </div>

          <div style={box}>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))", gap: 12 }}>
              {schema.features.map((f) => (
                <label key={f.name} style={{ display: "flex", flexDirection: "column", fontSize: 14 }}>
                  {f.label}
                  {f.unit ? ` (${f.unit})` : ""}
                  {f.type === "select" ? (
                    <select value={values[f.name]} onChange={(e) => setValues({ ...values, [f.name]: Number(e.target.value) })}>
                      {f.options.map((o) => (
                        <option key={o.value} value={o.value}>{o.label}</option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="number"
                      min={f.min}
                      max={f.max}
                      step="any"
                      value={values[f.name]}
                      onChange={(e) => setValues({ ...values, [f.name]: e.target.value === "" ? "" : Number(e.target.value) })}
                    />
                  )}
                </label>
              ))}
            </div>
            <p style={{ fontSize: 14 }}>
              Optional retinal fundus photo (PNG or JPEG, max 10 MB):{" "}
              <input type="file" accept="image/png,image/jpeg" onChange={(e) => setImage(e.target.files[0] || null)} />
            </p>
            <button onClick={run} disabled={busy} style={{ padding: "8px 16px" }}>
              {busy ? "Working..." : "Predict"}
            </button>
          </div>
        </>
      )}

      {result && (
        <div style={box}>
          <h2>Raw result (temporary view)</h2>
          <p style={{ fontSize: 14 }}>
            Risks from the graph model ({result.primary_model}):{" "}
            {Object.entries(result.risks).map(([d, r]) => `${d.toUpperCase()} ${(r.probability * 100).toFixed(1)}% (${r.level})`).join(", ")}
          </p>
          <p style={{ fontSize: 14 }}>
            Image used: {String(result.modalities_used.image)}. Placeholder used: {String(result.modalities_used.image_placeholder_used)}
          </p>
        </div>
      )}
    </div>
  );
}