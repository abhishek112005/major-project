const POS = { CVD: [300, 55], DM: [90, 235], CKD: [510, 235] };
const R = 38;

function shorten(a, b, r) {
  const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
  return [a[0] + (dx / len) * r, a[1] + (dy / len) * r];
}

export default function GraphView({ edges }) {
  return (
    <div>
      <h2>Disease interaction graph</h2>
      <svg viewBox="0 0 600 300" style={{ width: "100%", maxWidth: 640, border: "1px solid #ddd", borderRadius: 6 }}>
        <defs>
          <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9"
                  markerUnits="userSpaceOnUse" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="#555" />
          </marker>
        </defs>
        {edges.edges.map((e) => {
          const a = POS[e.source], b = POS[e.target];
          const p0 = shorten(a, b, R + 4), p1 = shorten(b, a, R + 10);
          const dx = p1[0] - p0[0], dy = p1[1] - p0[1], len = Math.hypot(dx, dy);
          const c = [(p0[0] + p1[0]) / 2 + (-dy / len) * 32, (p0[1] + p1[1]) / 2 + (dx / len) * 32];
          const mid = [0.25 * p0[0] + 0.5 * c[0] + 0.25 * p1[0], 0.25 * p0[1] + 0.5 * c[1] + 0.25 * p1[1]];
          return (
            <g key={e.edge}>
              <path d={`M${p0[0]},${p0[1]} Q${c[0]},${c[1]} ${p1[0]},${p1[1]}`} fill="none"
                    stroke="#555" strokeWidth={1 + 7 * e.relative_strength} markerEnd="url(#arr)" opacity="0.8" />
              <text x={mid[0]} y={mid[1]} fontSize="12" textAnchor="middle" fill="#222"
                    stroke="#fff" strokeWidth="3" paintOrder="stroke">
                {e.delta_logit >= 0 ? "+" : ""}{e.delta_logit.toFixed(2)}
              </text>
            </g>
          );
        })}
        {Object.entries(POS).map(([n, [x, y]]) => (
          <g key={n}>
            <circle cx={x} cy={y} r={R} fill="#e3f2fd" stroke="#1565c0" strokeWidth="2" />
            <text x={x} y={y + 5} textAnchor="middle" fontSize="16" fontWeight="700">{n}</text>
          </g>
        ))}
      </svg>
      <p style={{ fontSize: 12, color: "#555" }}>
        Line thickness = relative size of the edge's effect on this person's model output. The number is the
        change in the target's logit when that edge is removed (the sign can differ between people). {edges.note}
      </p>
    </div>
  );
}