export const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

// Shown only if the backend cannot be reached. Must match core/notes.py BANNER.
export const FALLBACK_BANNER =
  "Research prototype. Not medical advice. Trained on unmatched public datasets with simulated image pairing.";

export async function getSchema() {
  const r = await fetch(`${API}/schema`);
  if (!r.ok) throw new Error(`schema request failed (${r.status})`);
  return r.json();
}

export async function getDemoPatients() {
  const r = await fetch(`${API}/demo-patients`);
  if (!r.ok) throw new Error(`demo patients request failed (${r.status})`);
  return r.json();
}

export async function predict(inputs, imageFile) {
  const body = new FormData();
  body.append("clinical", JSON.stringify(inputs));
  if (imageFile) body.append("image", imageFile);
  const r = await fetch(`${API}/predict`, { method: "POST", body });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = j.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => (typeof x === "string" ? x : x.msg)).join("; ") : `request failed (${r.status})`);
  }
  return j;
}