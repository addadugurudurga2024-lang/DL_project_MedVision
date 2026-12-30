"""
MedVision AI — Unit Tests for Stage 7.10: Validation Status & Decision Model Reconciliation
Location: tests/test_validation_status_model.py

Tests:
1. Verification of TechnicalStatus and ValidationStatus enumerations.
2. Verification of ScreeningDecision and ScreeningStatus enumerations.
3. Decoupling of technical syntax validation from medical domain screening.
4. ValidationResult properties: is_valid and is_inference_eligible.
5. Bidirectional synchronization between error_message and errors list.
6. StatusCompatibilityWrapper for backward-compatible status transitions.
7. ValidationResult.to_dict() schema completeness and serialization.
8. Pipeline naming parity (transparent imports from pipeline and validation_pipeline).
9. Integration validation: synthetic input produces harmonized status and decision fields.
"""

import io
import unittest
import numpy as np
from PIL import Image

from src.validation.file_validator import (
    ValidationStatus,
    TechnicalStatus,
    ScreeningDecision,
    ValidationStage,
    ValidationErrorCode,
)
from src.validation.content_screening import (
    ScreeningStatus,
)
from src.validation.validation_pipeline import (
    ValidationPipeline,
    ValidationResult,
    StatusCompatibilityWrapper,
)
import src.validation.pipeline as validation_alias_module


class TestValidationStatusModel(unittest.TestCase):
    """Unit tests verifying harmonized status enumerations, properties, and pipeline aliases."""

    def test_01_validation_status_enum_values(self):
        """Verify TechnicalStatus/ValidationStatus includes VALID, WARNING, REJECTED, UNSUPPORTED."""
        self.assertIs(TechnicalStatus, ValidationStatus)
        self.assertEqual(ValidationStatus.VALID.value, "VALID")
        self.assertEqual(ValidationStatus.WARNING.value, "WARNING")
        self.assertEqual(ValidationStatus.REJECTED.value, "REJECTED")
        self.assertEqual(ValidationStatus.UNSUPPORTED.value, "UNSUPPORTED")
        # Verify backward compatibility aliases
        self.assertEqual(ValidationStatus.INVALID.value, "INVALID")
        self.assertEqual(ValidationStatus.INDETERMINATE.value, "INDETERMINATE")

    def test_02_screening_decision_enum_values(self):
        """Verify ScreeningDecision/ScreeningStatus includes ACCEPT, REJECT, INDETERMINATE."""
        self.assertIs(ScreeningStatus, ScreeningDecision)
        self.assertEqual(ScreeningDecision.ACCEPT.value, "ACCEPT")
        self.assertEqual(ScreeningDecision.REJECT.value, "REJECT")
        self.assertEqual(ScreeningDecision.INDETERMINATE.value, "INDETERMINATE")

    def test_03_is_valid_property_logic(self):
        """Verify is_valid evaluates True for VALID/WARNING and False for REJECTED/UNSUPPORTED."""
        # VALID -> is_valid == True
        res_valid = ValidationResult(status=ValidationStatus.VALID)
        self.assertTrue(res_valid.is_valid)

        # WARNING -> is_valid == True
        res_warn = ValidationResult(status=ValidationStatus.WARNING)
        self.assertTrue(res_warn.is_valid)

        # REJECTED -> is_valid == False
        res_reject = ValidationResult(status=ValidationStatus.REJECTED)
        self.assertFalse(res_reject.is_valid)

        # UNSUPPORTED -> is_valid == False
        res_unsupp = ValidationResult(status=ValidationStatus.UNSUPPORTED)
        self.assertFalse(res_unsupp.is_valid)

        # INVALID -> is_valid == False
        res_inv = ValidationResult(status=ValidationStatus.INVALID)
        self.assertFalse(res_inv.is_valid)

        # Manual override
        res_valid.is_valid = False
        self.assertFalse(res_valid.is_valid)

    def test_04_is_inference_eligible_logic(self):
        """Verify is_inference_eligible requires both is_valid and screening_decision==ACCEPT."""
        # Valid + ACCEPT -> Eligible
        res_eligible = ValidationResult(
            status=ValidationStatus.VALID,
            screening_decision=ScreeningDecision.ACCEPT,
        )
        self.assertTrue(res_eligible.is_inference_eligible)

        # Warning + ACCEPT -> Eligible
        res_warn_eligible = ValidationResult(
            status=ValidationStatus.WARNING,
            screening_decision=ScreeningDecision.ACCEPT,
        )
        self.assertTrue(res_warn_eligible.is_inference_eligible)

        # Valid + INDETERMINATE -> Ineligible
        res_indet = ValidationResult(
            status=ValidationStatus.VALID,
            screening_decision=ScreeningDecision.INDETERMINATE,
        )
        self.assertFalse(res_indet.is_inference_eligible)

        # Valid + REJECT -> Ineligible
        res_screen_reject = ValidationResult(
            status=ValidationStatus.VALID,
            screening_decision=ScreeningDecision.REJECT,
        )
        self.assertFalse(res_screen_reject.is_inference_eligible)

        # Technical REJECT + ACCEPT -> Ineligible (technical validity prerequisite violated)
        res_tech_reject = ValidationResult(
            status=ValidationStatus.REJECTED,
            screening_decision=ScreeningDecision.ACCEPT,
        )
        self.assertFalse(res_tech_reject.is_inference_eligible)

    def test_05_error_message_and_errors_list_synchronization(self):
        """Verify errors list is populated when error_message is supplied."""
        res_with_err = ValidationResult(
            status=ValidationStatus.REJECTED,
            error_message="Corrupted header signature.",
            error_code=ValidationErrorCode.FILE_SIGNATURE_MISMATCH,
        )
        self.assertEqual(res_with_err.error_message, "Corrupted header signature.")
        self.assertIn("Corrupted header signature.", res_with_err.errors)

        # Custom errors list preserves additional entries without duplication
        res_custom_errs = ValidationResult(
            status=ValidationStatus.REJECTED,
            error_message="Primary error",
            errors=["Primary error", "Secondary diagnostic warning"],
        )
        self.assertEqual(len(res_custom_errs.errors), 2)
        self.assertEqual(res_custom_errs.errors[0], "Primary error")

    def test_06_technical_status_and_screening_decision_separation(self):
        """Verify TechnicalStatus and ScreeningDecision are strictly separated without unexpected equality."""
        res = ValidationResult(
            status=ValidationStatus.VALID,
            screening_decision=ScreeningDecision.INDETERMINATE,
        )
        self.assertEqual(res.status, ValidationStatus.VALID)
        self.assertNotEqual(res.status, ValidationStatus.INDETERMINATE)
        self.assertEqual(res.screening_decision, ScreeningDecision.INDETERMINATE)
        self.assertNotEqual(res.screening_decision, ScreeningDecision.ACCEPT)
        self.assertTrue(res.is_valid)
        self.assertFalse(res.is_inference_eligible)

    def test_07_validation_result_to_dict_completeness(self):
        """Verify to_dict returns all mandatory fields conforming to API contract and is strictly JSON-serializable."""
        import json
        res = ValidationResult(
            is_valid=True,
            status=ValidationStatus.VALID,
            validation_stage=ValidationStage.PIPELINE_COMPLETE,
            detected_format="png",
            detected_mime="image/png",
            file_size_bytes=4096,
            file_name="chest_radiograph.png",
            image_width=512,
            image_height=512,
            image_mode="RGB",
            screening_decision=ScreeningDecision.INDETERMINATE,
            screening_reason="Raster image requires research disclaimer.",
            warnings=["Educational/Research disclaimer."],
            errors=[],
            metadata={"source": "unit_test"},
        )
        d = res.to_dict()

        # Strict JSON-serializability check
        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)

        expected_keys = {
            "is_valid",
            "status",
            "validation_stage",
            "detected_format",
            "detected_mime",
            "file_size_bytes",
            "file_name",
            "image_dimensions",
            "image_mode",
            "is_suitable_for_inference",
            "is_inference_eligible",
            "screening_status",
            "screening_decision",
            "screening_reason",
            "error_code",
            "error_message",
            "warnings",
            "errors",
            "metadata",
        }
        self.assertTrue(expected_keys.issubset(set(d.keys())))
        self.assertEqual(d["status"], "VALID")
        self.assertEqual(d["screening_decision"], "INDETERMINATE")
        self.assertEqual(d["screening_status"], "INDETERMINATE")
        self.assertFalse(d["is_inference_eligible"])
        self.assertTrue(d["is_valid"])

    def test_08_pipeline_naming_parity(self):
        """Verify imports from src.validation.pipeline and src.validation.validation_pipeline are identical."""
        from src.validation.pipeline import ValidationPipeline as VP_alias
        from src.validation.validation_pipeline import ValidationPipeline as VP_canon
        self.assertIs(VP_alias, VP_canon)

        from src.validation.pipeline import ValidationResult as VR_alias
        from src.validation.validation_pipeline import ValidationResult as VR_canon
        self.assertIs(VR_alias, VR_canon)

        # Check module alias export attributes
        self.assertTrue(hasattr(validation_alias_module, "ValidationPipeline"))
        self.assertTrue(hasattr(validation_alias_module, "ValidationResult"))
        self.assertTrue(hasattr(validation_alias_module, "TechnicalStatus"))
        self.assertTrue(hasattr(validation_alias_module, "ScreeningDecision"))

    def test_09_pipeline_integration_status_model(self):
        """Verify pipeline execution produces valid technical status and decoupled screening decision."""
        # Create synthetic valid raster image
        arr = np.random.normal(128, 30, (128, 128)).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="L")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw_bytes = buf.getvalue()

        pipeline = ValidationPipeline()
        res = pipeline.validate(raw_bytes, filename_hint="valid_test.png")

        # Technical validation succeeded
        self.assertTrue(res.is_valid)
        self.assertEqual(res.status, ValidationStatus.VALID)
        self.assertNotEqual(res.status, ValidationStatus.INDETERMINATE)

        # Content screening decision is decoupled
        self.assertEqual(res.screening_decision, ScreeningDecision.INDETERMINATE)
        self.assertEqual(res.screening_status, "INDETERMINATE")
        self.assertEqual(res.validation_stage, ValidationStage.PIPELINE_COMPLETE)
        self.assertIsInstance(res.errors, list)
        self.assertEqual(len(res.errors), 0)
        self.assertIsInstance(res.warnings, list)


if __name__ == "__main__":
    unittest.main()

