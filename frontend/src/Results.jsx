
import GraphView from "./GraphView.jsx";
import ImagePanel from "./ImagePanel.jsx";
import RiskCards from "./RiskCards.jsx";
import ShapChart from "./ShapChart.jsx";

const box = { border: "1px solid #ccc", borderRadius: 6, padding: 12, marginTop: 12 };

export default function Results({ result }) {
  return (
    <>
      <div style={box}><RiskCards result={result} /></div>
      <div style={box}><ShapChart shap={result.shap} /></div>
      <div style={box}><ImagePanel image={result.image} /></div>
      <div style={box}><GraphView edges={result.edge_influences} /></div>
    </>
  );
}