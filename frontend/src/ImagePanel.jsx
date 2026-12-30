export default function ImagePanel({ image }) {
  return (
    <div>
      <div className="panel-kicker">IMAGE BRANCH <span>·</span> APTOS RETINAL MODEL</div>
      <h3>Retinal image signal</h3>
      {!image ? (
        <div className="empty-image"><span className="empty-image-icon">◌</span><div><strong>No image was added</strong><p>The fusion model used its learned image placeholder. Its output is based on the clinical input.</p></div></div>
      ) : (
        <>
          <p className="panel-intro">Predicted DR grade: <strong>{image.grade_name}</strong> (grade {image.grade}). {image.note}</p>
          <div className="image-content">
            <img alt="Grad-CAM overlay showing regions used for the retinal grade prediction" src={`data:image/png;base64,${image.gradcam_png_base64}`} />
            <div className="grade-list"><strong>Grade probabilities</strong>{image.grade_probs.map((p, k) => <div className="grade-row" key={k}><span>Grade {k}</span><strong>{(p * 100).toFixed(1)}%</strong></div>)}<p>The overlay highlights regions that influenced the grade prediction. It is not evidence of disease.</p></div>
          </div>
          <p className="image-simulation-note">{image.expected_input}</p>
        </>
      )}
    </div>
  );
}
