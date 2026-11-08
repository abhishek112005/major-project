export default function ImagePanel({ image }) {
  if (!image) {
    return (
      <div>
        <h2>Retinal image</h2>
        <p style={{ fontSize: 14 }}>No image supplied. The model used its learned placeholder for the image input.</p>
      </div>
    );
  }
  return (
    <div>
      <h2>Retinal image</h2>
      <p style={{ fontSize: 14 }}>
        DR grade: <strong>{image.grade_name}</strong> (grade {image.grade}). {image.note}
      </p>
      <p style={{ fontSize: 12 }}>{image.expected_input}</p>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-start" }}>
        <img
          alt="Grad-CAM overlay"
          width={224}
          height={224}
          src={`data:image/png;base64,${image.gradcam_png_base64}`}
          style={{ border: "1px solid #ccc" }}
        />
        <div style={{ fontSize: 13 }}>
          <div>Grade probabilities</div>
          {image.grade_probs.map((p, k) => (
            <div key={k}>Grade {k}: {(p * 100).toFixed(1)}%</div>
          ))}
          <p style={{ maxWidth: 320, color: "#555" }}>
            The coloured overlay (Grad-CAM) shows image regions that most influenced the grade prediction.
            It is not evidence of disease.
          </p>
        </div>
      </div>
    </div>
  );
}