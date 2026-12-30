import { useState } from "react";
import "./graph.css";

const POS = { CVD: [300, 55], DM: [90, 235], CKD: [510, 235] };
const NODES = ["CVD", "DM", "CKD"];
const DETAILS = {
  CVD: "Cardiovascular disease output",
  DM: "Diabetes output",
  CKD: "Chronic kidney disease output",
};
const R = 39;

function shorten(a, b, r) {
  const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
  return [a[0] + (dx / len) * r, a[1] + (dy / len) * r];
}

export default function GraphView({ edges }) {
  const [selectedNode, setSelectedNode] = useState("CVD");
  const [selectedEdge, setSelectedEdge] = useState(null);
  const activeEdge = edges.edges.find((e) => e.edge === selectedEdge) ||
    edges.edges.find((e) => e.source === selectedNode || e.target === selectedNode) || edges.edges[0];
  const connected = edges.edges.filter((e) => e.source === selectedNode || e.target === selectedNode);

  const chooseNode = (node) => {
    setSelectedNode(node);
    const nearby = edges.edges.find((e) => e.source === node || e.target === node);
    setSelectedEdge(nearby?.edge || null);
  };

  return (
    <div className="graph-explorer">
      <div className="graph-heading-row">
        <div>
          <div className="panel-kicker">THE CORE IDEA <span>·</span> DISEASE-TO-DISEASE MESSAGE PASSING</div>
          <h3>Explore the disease graph</h3>
          <p className="panel-intro">Choose a disease or connection to see how this GNN passes information between its three outputs.</p>
        </div>
        <span className="gnn-chip"><span className="gnn-chip-dot" /> GNN MODEL</span>
      </div>

      <div className="graph-layout">
        <div className="graph-canvas-wrap">
          <div className="graph-canvas-label"><span>CLINICAL PATHWAY PRIOR</span><span>SELECT A NODE OR ARROW</span></div>
          <svg className="graph-svg interactive-graph" viewBox="0 0 600 300" role="group" aria-label="Interactive graph of disease connections">
            <defs>
              <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9"
                      markerUnits="userSpaceOnUse" orient="auto">
                <path d="M0,0 L10,5 L0,10 z" fill="#63796b" />
              </marker>
            </defs>
            {edges.edges.map((e) => {
              const a = POS[e.source], b = POS[e.target];
              const p0 = shorten(a, b, R + 5), p1 = shorten(b, a, R + 12);
              const dx = p1[0] - p0[0], dy = p1[1] - p0[1], len = Math.hypot(dx, dy);
              const sign = e.source === "CKD" && e.target === "CVD" ? -1 : 1;
              const c = [(p0[0] + p1[0]) / 2 + (-dy / len) * 33 * sign, (p0[1] + p1[1]) / 2 + (dx / len) * 33 * sign];
              const mid = [0.25 * p0[0] + 0.5 * c[0] + 0.25 * p1[0], 0.25 * p0[1] + 0.5 * c[1] + 0.25 * p1[1]];
              const isSelected = activeEdge?.edge === e.edge;
              const isConnected = e.source === selectedNode || e.target === selectedNode;
              return (
                <g key={e.edge} className={`graph-edge ${isSelected ? "selected" : ""} ${isConnected ? "connected" : "dimmed"}`}
                   onClick={() => { setSelectedNode(e.target); setSelectedEdge(e.edge); }}
                   onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); setSelectedNode(e.target); setSelectedEdge(e.edge); } }}
                   role="button" tabIndex="0" aria-label={`${e.source} to ${e.target}, model edge effect ${e.delta_logit >= 0 ? "plus" : "minus"} ${Math.abs(e.delta_logit).toFixed(3)} logits`}>
                  <path className="edge-hit" d={`M${p0[0]},${p0[1]} Q${c[0]},${c[1]} ${p1[0]},${p1[1]}`} />
                  <path className="edge-visible" d={`M${p0[0]},${p0[1]} Q${c[0]},${c[1]} ${p1[0]},${p1[1]}`} strokeWidth={isSelected ? 4 : 2}
                        markerEnd="url(#arr)" />
                  <circle className="edge-label-bg" cx={mid[0]} cy={mid[1]} r="16" />
                  <text className="edge-label" x={mid[0]} y={mid[1] + 3} textAnchor="middle">
                    {e.delta_logit >= 0 ? "+" : "−"}{Math.abs(e.delta_logit).toFixed(2)}
                  </text>
                </g>
              );
            })}
            {Object.entries(POS).map(([node, [x, y]]) => (
              <g key={node} className={`graph-node ${selectedNode === node ? "active" : ""}`} role="button" tabIndex="0"
                 aria-label={`Select ${node}: ${DETAILS[node]}`} aria-pressed={selectedNode === node}
                 onClick={() => chooseNode(node)}
                 onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); chooseNode(node); } }}>
                <circle className="node-halo" cx={x} cy={y} r={R + 7} />
                <circle className="node-circle" cx={x} cy={y} r={R} />
                <text className="node-title" x={x} y={y + 4} textAnchor="middle">{node}</text>
                <text className="node-caption" x={x} y={y + R + 17} textAnchor="middle">{node === "CVD" ? "HEART & VESSELS" : node === "DM" ? "GLUCOSE" : "KIDNEY"}</text>
              </g>
            ))}
          </svg>
          <div className="graph-legend"><span><i className="legend-line" /> Directed message path</span><span><i className="legend-circle" /> Disease output node</span></div>
        </div>

        <aside className="edge-inspector" aria-live="polite">
          <div className="inspector-label">INSPECTING NODE</div>
          <div className="inspector-node">{selectedNode}<span>{DETAILS[selectedNode]}</span></div>
          <div className="inspector-label connection-label">CONNECTED PATHS <span>{connected.length}</span></div>
          <div className="connection-list">
            {connected.map((e) => (
              <button type="button" key={e.edge} className={`connection-button ${activeEdge?.edge === e.edge ? "chosen" : ""}`}
                      onClick={() => { setSelectedNode(e.target); setSelectedEdge(e.edge); }}>
                <span className="connection-path"><b>{e.source}</b><i>→</i><b>{e.target}</b></span>
                <span className={`connection-delta ${e.delta_logit < 0 ? "negative" : ""}`}>{e.delta_logit >= 0 ? "+" : "−"}{Math.abs(e.delta_logit).toFixed(3)}</span>
              </button>
            ))}
            {!connected.length && <p className="no-connections">No connected edges for this node in the current graph.</p>}
          </div>
          {activeEdge && <div className="edge-effect">
            <div className="inspector-label">SELECTED EDGE EFFECT</div>
            <div className="effect-route">{activeEdge.source}<span>→</span>{activeEdge.target}</div>
            <div className={`effect-number ${activeEdge.delta_logit < 0 ? "negative" : ""}`}>{activeEdge.delta_logit >= 0 ? "+" : "−"}{Math.abs(activeEdge.delta_logit).toFixed(3)} <small>logit</small></div>
            <p>{activeEdge.delta_logit >= 0 ? "Keeping this message raises" : "Keeping this message lowers"} the target node’s raw score by {Math.abs(activeEdge.delta_logit).toFixed(3)} compared with removing this edge for this input.</p>
          </div>}
        </aside>
      </div>
      <p className="graph-caveat">{edges.note} The arrows are a modelling prior; they do not prove disease causation. Edge effects describe this model’s behaviour for the current input.</p>
    </div>
  );
}
