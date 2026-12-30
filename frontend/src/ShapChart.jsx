export default function ShapChart({ shap }) {
  const names = { cvd: "CVD", dm: "Diabetes", ckd: "CKD" };
  return (
    <div>
      <div className="panel-kicker">CLINICAL MODEL <span>·</span> FEATURE CONTRIBUTIONS</div>
      <h3>Which inputs shaped its score?</h3>
      <p className="panel-intro">A compact view of each clinical model’s strongest feature contributions.</p>
      <div className="shap-grid">
        {Object.entries(shap.top_features).map(([d, items]) => {
          const max = Math.max(...items.map((i) => Math.abs(i.shap))) || 1;
          return (
            <div key={d}>
              <strong className="shap-disease">{names[d]}</strong>
              {items.map((i) => (
                <div className="shap-item" key={i.feature}>
                  <div className="shap-label">{i.label} <span>{Number(i.value.toFixed(2))}</span></div>
                  <div className="shap-bar-row">
                    <div
                      className={`shap-bar ${i.shap >= 0 ? "positive" : "negative"}`}
                      style={{ width: `${(Math.abs(i.shap) / max) * 78}%` }}
                    />
                    <span className="shap-number">{i.shap >= 0 ? "+" : ""}{i.shap.toFixed(3)}</span>
                  </div>
                </div>
              ))}
            </div>
          );
        })}
      </div>
      <p className="panel-footnote">
        Green pushes the clinical submodel score up; rust pushes it down. These values are log-odds contributions. {shap.scope_note}
      </p>
    </div>
  );
}
