const colors = { low: "#2e7d32", medium: "#b26a00", high: "#b00020" };

function pct(p) {
  return `${(p * 100).toFixed(1)}%`;
}

export default function RiskCards({ result }) {
  const names = { cvd: "Cardiovascular disease", dm: "Diabetes", ckd: "Chronic kidney disease" };
  const mlp = result.mlp_comparison;
  return (
    <div>
      <h2>Estimated risk (graph model)</h2>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 12 }}>
        {Object.entries(result.risks).map(([d, r]) => (
          <div key={d} style={{ border: `2px solid ${colors[r.level]}`, borderRadius: 8, padding: 12 }}>
            <div style={{ fontSize: 14 }}>{names[d]}</div>
            <div style={{ fontSize: 32, fontWeight: 700, color: colors[r.level] }}>{pct(r.probability)}</div>
            <div style={{ fontSize: 14 }}>Level: {r.level}</div>
            <div style={{ fontSize: 12, color: "#555", marginTop: 6 }}>
              MLP comparison: {pct(mlp.risks[d].probability)} ({mlp.risks[d].level})
            </div>
            {r.simulation_note && (
              <div style={{ fontSize: 12, background: "#fff3cd", padding: 6, marginTop: 6, borderRadius: 4 }}>
                {r.simulation_note}
              </div>
            )}
          </div>
        ))}
      </div>
      <p style={{ fontSize: 12, color: "#555" }}>
        Low, medium and high are display bands only (arbitrary cut-offs). {mlp.note}
      </p>
    </div>
  );
}