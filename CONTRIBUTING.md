# Contributing to MedVision AI (RADiX)

Thank you for your interest in reviewing or extending this research prototype.

## Scope & Scientific Ground Rules

1. **Preserve Research Integrity:** Never train, tune thresholds, or select hyperparameters on official test partitions (`artifacts/splits/test.csv`), and maintain strict patient-level separation (`train`, `validation`, `test`).
2. **Preserve Honest Scientific Communication:** Raw sigmoid outputs (`[0, 1]`) are uncalibrated network outputs and must not be represented as clinical probabilities or diagnoses. Grad-CAM overlays must always be labeled as exploratory gradient attributions rather than lesion segmentation.
3. **Never Commit Datasets or Secrets:** Do not add patient radiographs, DICOM files, `.env` secrets, MongoDB dumps, or model binaries (`*.pth`) to version control.
4. **Canonical Label Order:** Keep the 4 output classes in fixed checkpoint order: `["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]`.

## Local Pull Request Checks

Before submitting changes:

```powershell
# Standalone backend unit, validation, and security tests
.\.venv\Scripts\python.exe -m unittest tests/test_densenet121_model.py tests/test_content_screening.py tests/test_dicom_privacy.py tests/test_dicom_validator.py tests/test_file_validator_security.py tests/test_image_decoder_security.py tests/test_validation_config_schema.py tests/test_validation_pipeline.py tests/test_validation_security.py tests/test_validation_status_model.py -v

# Frontend checks
npm --prefix frontend run typecheck
node --test frontend/tests/frontendLogic.test.ts
npm --prefix frontend run build
```
