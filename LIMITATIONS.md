# Limitations

**Research prototype. Not medical advice. Trained on unmatched public datasets with simulated image pairing.**

## Simulated image pairing

- **The image and patient pairs are simulated.** No image belongs to the person it is paired with. The clinical records come from NHANES and the retinal images from APTOS 2019.
- **The DM gain under DM-conditioned pairing is a simulation artefact.** In that mode, images with retinopathy are assigned more often to people labelled diabetic. Under random pairing the gain is absent.
- The served model uses DM-conditioned pairing, so any influence of an uploaded image on DM risk comes from the simulation.
- Results with images say nothing about whether retinal images improve risk prediction in real patients.

## Data and labels

- **NHANES is cross-sectional.** The models identify conditions present at the time of the survey. They do not predict future disease.
- **CVD and DM are self-reported.** Undiagnosed disease is counted as negative.
- **The CKD label comes from a single visit.** Clinical diagnosis needs the abnormality to persist for at least three months.
- **Survey weights were not used.** The results do not estimate prevalence or performance for the US population.
- CKD labels are missing for 2466 of 8153 adults, and those people are excluded from CKD training and evaluation.
- HbA1c and glucose reflect treatment in people already diagnosed with diabetes, which affects the DM model.

## Evaluation

- **There is no external validation.** All test data come from the same sources as the training data.
- There is one train, validation and test split. Confidence intervals resample test people and average over five training seeds, so they do not capture variation from the split.
- No correction was made for multiple comparisons.
- The six comparisons of the pathway model against clinical only were added after the original set of 36.
- Each random graph shares 3 of its 4 edges with the pathway graph, so the random-graph comparison is a weak test of the clinical edges.
- Reliability at high predicted risk rests on few people.
- Image-only results use about 500 distinct test images.

## Models and explanations

- The image model is much weaker on mild, severe and proliferative retinopathy than on images without retinopathy.
- SHAP values describe the clinical XGBoost models only, not the fused output.
- Grad-CAM maps and edge influences describe model behaviour. They are not causal and not clinically validated.
- The risk bands (low, medium, high) are display choices, not clinical thresholds.
- Performance was not examined by age, sex or ethnicity.

## Use

Not validated clinically. Do not use it for diagnosis or treatment decisions.
