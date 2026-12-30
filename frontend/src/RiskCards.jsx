import "./calculations.css";

const colors = { low: "#39715c", medium: "#a66b28", high: "#a94d43" };
const graphNames = { cvd: "CVD", dm: "DM", ckd: "CKD" };

function pct(p) {
  return `${(p * 100).toFixed(1)}%`;
}

export default function RiskCards({ result }) {
  const names = { cvd: "Cardiovascular disease", dm: "Diabetes", ckd: "Chronic kidney disease" };
  const mlp = result.mlp_comparison;
  return (
    <div>
      <div className="panel-kicker">THE GRAPH MODEL <span>·</span> PROBABILITY OUTPUT</div>
      <h3>Three model estimates</h3>
      <p className="panel-intro">The number is the model’s estimated probability for a label in its dataset.</p>
      <div className="risk-grid">
        {Object.entries(result.risks).map(([d, r]) => {
          const incoming = result.edge_influences.edges.filter((edge) => edge.target === graphNames[d]);
          return <div className="risk-card" key={d} style={{ "--risk-color": colors[r.level] }}>
            <div className="risk-name">{names[d]}</div>
            <div className="risk-value">{pct(r.probability)}</div>
            <div className="risk-level"><span /> {r.level} display band</div>
            <div className="comparison-value">
              <span>MLP comparison</span><strong>{pct(mlp.risks[d].probability)}</strong>
            </div>
            
            <details className="calculation-details">
              <summary>How this output was calculated <span aria-hidden="true">＋</span></summary>
              <div className="calculation-body">
                <p className="calculation-intro">This disease head starts from the clinical model score, combines the available input representations, and produces a graph-model score.</p>
                <div className="calculation-step"><span>01</span><div><strong>Clinical model score</strong><code>{r.clinical_logit.toFixed(3)}</code><small>Raw XGBoost margin for this disease; it is one input to fusion, not a probability.</small></div></div>
                <div className="calculation-step"><span>02</span><div><strong>GNN output before calibration</strong><code>{r.fusion_logit.toFixed(3)}</code><small>Final disease-node logit after modality fusion, graph message passing, and node readout. {result.modalities_used.image ? "Clinical data and retinal embedding were supplied." : "Clinical data was supplied; the learned image placeholder was used."}</small></div></div>
                <div className="calculation-step"><span>03</span><div><strong>Validation-fitted calibration</strong><code>{r.fusion_logit.toFixed(3)} ÷ {r.temperature.toFixed(3)} {r.bias < 0 ? "−" : "+"} {Math.abs(r.bias).toFixed(3)} = {r.calibrated_logit.toFixed(3)}</code><small>Temperature: {r.temperature.toFixed(3)} · Bias: {r.bias >= 0 ? "+" : "−"}{Math.abs(r.bias).toFixed(3)}. These were fitted on labelled validation data.</small></div></div>
                <div className="calculation-final"><span>04 · Convert calibrated logit with sigmoid</span><code>1 ÷ (1 + e<sup>−{r.calibrated_logit.toFixed(3)}</sup>) = {pct(r.probability)}</code></div>
                <div className="calculation-edges"><strong>Incoming graph messages</strong>
                  {incoming.length ? incoming.map((edge) => <div className="calculation-edge" key={edge.edge}><span>{edge.source} → {edge.target}</span><b className={edge.delta_logit < 0 ? "negative" : ""}>{edge.delta_logit >= 0 ? "+" : "−"}{Math.abs(edge.delta_logit).toFixed(3)} logit</b><small>Score change when this edge is kept versus removed, for this input. Edge effects are not additive parts of the final score.</small></div>) : <small>No disease-to-disease edges send messages into this node in the selected graph; its GNN update uses its own node state.</small>}
                </div>
                <p className="calculation-disclaimer">The low / medium / high label is assigned after the probability is calculated using arbitrary UI cutoffs. None of these values is a diagnosis or a clinical risk estimate.</p>
              </div>
            </details>
          </div>
        })}
      </div>
      <p className="risk-footnote">
        Low / medium / high are arbitrary interface bands, not clinical thresholds. {mlp.note}
      </p>
    </div>
  );
}
