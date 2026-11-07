import { useEffect, useState } from "react";
import { FALLBACK_BANNER, getSchema } from "./api.js";

export default function App() {
  const [schema, setSchema] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getSchema().then(setSchema).catch((e) => setError(e.message));
  }, []);

  const banner = schema ? schema.banner : FALLBACK_BANNER;

  return (
    <div style={{ fontFamily: "system-ui, sans-serif", maxWidth: 900, margin: "0 auto", padding: 16 }}>
      <div style={{ background: "#fff3cd", border: "1px solid #e0c36a", padding: 10, borderRadius: 6 }}>
        <strong>{banner}</strong>
      </div>
      <h1>Cardiometabolic risk prototype</h1>
      {error && <p style={{ color: "#b00020" }}>Cannot reach the backend: {error}. Is uvicorn running on port 8000?</p>}
      {!schema && !error && <p>Loading...</p>}
      {schema && <p>{schema.features.length} input fields loaded from /schema.</p>}
    </div>
  );
}