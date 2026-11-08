export default function ShapChart({ shap }) {
  const names = { cvd: "CVD", dm: "Diabetes", ckd: "CKD" };
  return (
    <div>
      <h2>Clinical feature contributions (SHAP)</h2>
      <p style={{ fontSize: 13 }}>{shap.scope_note}</p>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12 }}>
        {Object.entries(shap.top_features).map(([d, items]) => {
          const max = Math.max(...items.map((i) => Math.abs(i.shap))) || 1;
          return (
            <div key={d}>
              <strong>{names[d]}</strong>
              {items.map((i) => (
                <div key={i.feature} style={{ fontSize: 12, marginTop: 6 }}>
                  {i.label} = {Number(i.value.toFixed(2))}
                  <div style={{ display: "flex", alignItems: "center" }}>
                    <div
                      style={{
                        height: 12,
                        width: `${(Math.abs(i.shap) / max) * 70}%`,
                        background: i.shap >= 0 ? "#1565c0" : "#ef6c00",
                      }}
                    />
                    <span style={{ marginLeft: 6 }}>{i.shap >= 0 ? "+" : ""}{i.shap.toFixed(3)}</span>
                  </div>
                </div>
              ))}
            </div>
          );
        })}
      </div>
      <p style={{ fontSize: 12, color: "#555" }}>
        Blue pushes the clinical sub-model score up, orange pushes it down. Values are in model log-odds units.
        They describe the model, not medical advice.
      </p>
    </div>
  );
}