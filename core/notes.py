"""User-facing caveat strings shared by training outputs, the backend and (via the API) the UI."""

BANNER = ("Research prototype. Not medical advice. Trained on unmatched public datasets "
          "with simulated image pairing.")

SIMULATION_NOTE = ("Any influence of the retinal image on diabetes (DM) risk comes from SIMULATED pairing: during "
                   "training, retinal images were randomly assigned to people with a probability that depends on "
                   "their DM label. It is an artifact of the simulation, not evidence that retinal images predict "
                   "diabetes in these patients.")
