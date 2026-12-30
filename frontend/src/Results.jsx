import GraphView from "./GraphView.jsx";
import ImagePanel from "./ImagePanel.jsx";
import RiskCards from "./RiskCards.jsx";
import ShapChart from "./ShapChart.jsx";

export default function Results({ result }) {
  return (
    <section className="results-section" aria-labelledby="results-title">
      <div className="results-heading">
        <div><div className="step-label">STEP 02 <span>·</span> MODEL OUTPUT</div><h2 id="results-title">What the model returned</h2></div>
        <span className="quiet-tag">Exploratory estimates</span>
      </div>
      <div className="results-caveat"><span>i</span><p><strong>Experimental outputs, not validated for health decisions.</strong> Clinical and retinal records were unmatched; image pairing was simulated.</p></div>
      <div className="results-grid">
        <div className="result-panel graph-panel"><GraphView edges={result.edge_influences} /></div>
        <div className="result-panel risk-panel"><RiskCards result={result} /></div>
        <div className="result-panel explain-panel"><ShapChart shap={result.shap} /></div>
        <div className="result-panel image-panel"><ImagePanel image={result.image} /></div>
      </div>
      <div id="about-results" className="reading-guide"><span className="guide-mark">?</span><div><strong>How to read this page</strong><p>Percentages are model outputs, not diagnoses. The coloured risk bands use arbitrary display cutoffs. Feature contributions describe the clinical submodel; graph effects describe how this model uses its chosen connections. Neither is a medical explanation.</p></div></div>
    </section>
  );
}
