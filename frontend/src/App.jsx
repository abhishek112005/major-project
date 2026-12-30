import { useEffect, useState } from "react";
import { getDemoPatients, getSchema, predict } from "./api.js";
import Results from "./Results.jsx";
import "./styles.css";

const sections = [
  { title: "About you", fields: ["age", "sex", "bmi", "smoking_status"] },
  { title: "Blood pressure", fields: ["sbp", "dbp", "hypertension_dx"] },
  { title: "Blood tests", fields: ["hba1c", "glucose", "total_chol", "hdl"] },
];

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

  const update = (name, value) => {
    setValues((current) => ({ ...current, [name]: value }));
    setResult(null);
  };
  const run = async (event) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const next = await predict(values, image);
      setResult(next);
      window.setTimeout(() => document.getElementById("results")?.scrollIntoView({ behavior: "smooth" }), 50);
    } catch (e) {
      setError(e.message);
      setResult(null);
    } finally {
      setBusy(false);
    }
  };

  const banner = "Research demonstration ·";

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="#top" aria-label="Fieldnote home"><span className="mark">F</span> MEDFUSE <span className="wordmark-sub">RESEARCH</span></a>
        <span className="topbar-note"><span className="status-dot" /> Interactive prototype</span>
      </header>

      <main id="top">
        <section className="intro">
          <div className="eyebrow">A STUDY IN MULTIMODAL HEALTH MODELS <span>·</span> 01</div>
          <h1>Health signals,<br /><em>made understandable.</em></h1>
          <p className="intro-copy">Explore how clinical measurements and retinal images move through a research model. Try a fictional example or enter values below.</p>
          <div className="notice"><span className="notice-icon">i</span><span>{banner}</span></div>
        </section>

        {!schema && !error && <div className="loading-card">Loading the input guide…</div>}
        {error && !schema && <div className="error-card" role="alert">Could not connect to the prediction service. {error}</div>}

        {schema && (
          <div className="workspace">
            <section className="input-card" aria-labelledby="input-title">
              <div className="card-heading">
                <div><div className="step-label">STEP 01 <span>·</span> INPUT</div><h2 id="input-title">Build an example</h2></div>
                <span className="quiet-tag">Fictional or self-entered</span>
              </div>
              <p className="section-copy">Use one of the examples to get started, or enter measurements in the fields.</p>

              <div className="examples">
                <div className="examples-label">QUICK EXAMPLES</div>
                <div className="example-list">
                  {demos.map((p, i) => (
                    <button className="example-button" type="button" key={p.id} onClick={() => updateAll(p.inputs, update)}>
                      <span className="example-index">0{i + 1}</span>{p.name}<span className="example-arrow">↗</span>
                    </button>
                  ))}
                </div>
                <div className="example-footnote">These profiles are invented for demonstration.</div>
              </div>

              <form onSubmit={run}>
                {sections.map((section, idx) => (
                  <fieldset className="field-section" key={section.title}>
                    <legend><span className="field-section-number">0{idx + 1}</span>{section.title}</legend>
                    <div className="field-grid">
                      {section.fields.map((name) => {
                        const f = schema.features.find((item) => item.name === name);
                        if (!f) return null;
                        return <label className="field" key={f.name}>
                          <span className="field-label">{f.label}{f.unit && <small>{f.unit}</small>}</span>
                          {f.type === "select" ? (
                            <select value={values[f.name] ?? f.default} onChange={(e) => update(f.name, Number(e.target.value))}>
                              {f.options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
                            </select>
                          ) : (
                            <input type="number" min={f.min} max={f.max} step="any" value={values[f.name] ?? f.default}
                              onChange={(e) => update(f.name, e.target.value === "" ? "" : Number(e.target.value))} />
                          )}
                        </label>;
                      })}
                    </div>
                  </fieldset>
                ))}

                <div className="image-upload">
                  <div className="upload-copy"><span className="upload-icon">＋</span><div><strong>Retinal photograph <span>OPTIONAL</span></strong><small>PNG or JPEG · up to 10 MB · fundus images only</small></div></div>
                  <label className="file-button">{image ? "Change image" : "Choose image"}<input type="file" accept="image/png,image/jpeg" onChange={(e) => { setImage(e.target.files?.[0] || null); setResult(null); }} /></label>
                  {image && <div className="file-name"><span>{image.name}</span><button type="button" onClick={() => { setImage(null); setResult(null); }} aria-label="Remove selected image">Remove</button></div>}
                </div>

                {error && <div className="error-card form-error" role="alert">Please check the entered values. {error}</div>}
                <div className="submit-row"><span className="submit-hint">No information is saved by this prototype.</span><button className="primary-button" type="submit" disabled={busy}>{busy ? <><span className="spinner" /> Working…</> : <>Explore output <span>→</span></>}</button></div>
              </form>
            </section>

            <aside className="side-note">
              <div className="side-note-kicker">WHAT THIS DEMO DOES</div>
              <h3>Three outcomes.<br />One model journey.</h3>
              <p>It estimates patterns associated with cardiovascular disease, diabetes, and chronic kidney disease in public research datasets.</p>
              <div className="outcome-list"><span><i>01</i> Cardiovascular disease</span><span><i>02</i> Diabetes</span><span><i>03</i> Chronic kidney disease</span></div>
              <div className="side-divider" />
              <div className="side-note-kicker">A NOTE ON THE IMAGE</div>
              <p className="small-note">The retinal photos and clinical records came from different people. Their pairing is simulated, so an image’s effect on diabetes output is not real-world evidence.</p>
              <a className="text-link" href="#about-results">How to read the output <span>↓</span></a>
            </aside>
          </div>
        )}

        {result && <div id="results"><Results result={result} /></div>}

        <footer className="footer"><span>MEDFUSE<span className="footer-sep">/</span> RESEARCH PROTOTYPE</span><a href="#top">Back to top ↑</a></footer>
      </main>
    </div>
  );
}

function updateAll(next, update) {
  Object.entries(next).forEach(([key, value]) => update(key, value));
}
