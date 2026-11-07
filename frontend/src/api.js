export const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

// Shown only if the backend cannot be reached. Must match core/notes.py BANNER.
export const FALLBACK_BANNER =
  "Research prototype. Not medical advice. Trained on unmatched public datasets with simulated image pairing.";

export async function getSchema() {
  const r = await fetch(`${API}/schema`);
  if (!r.ok) throw new Error(`schema request failed (${r.status})`);
  return r.json();
}