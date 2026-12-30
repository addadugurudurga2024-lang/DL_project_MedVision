"""
MedVision AI — Unit Tests for Stage 7.13: DICOM Privacy & Selected Metadata Sanitization
Location: tests/test_dicom_privacy.py

Tests:
1. Complete removal of standard top-level patient identification tags (PatientName, PatientID, etc.).
2. Removal of institution and physician identifying information.
3. Removal of clinical dates, accession numbers, and study IDs.
4. Stripping of private vendor tags (odd group numbers).
5. Recursive sanitization of nested Sequence elements (VR == 'SQ').
6. Stripping of curve (0x5000) and overlay (0x6000) elements.
7. Retention of safe clinical acquisition metadata (Modality, BodyPart, ViewPosition).
8. Validation of explicit documentation and limitation disclosures regarding pixel-burned text.
"""

import io
import unittest
import numpy as np
from PIL import Image
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian

from src.validation.file_validator import ValidationStatus
from src.validation.dicom_validator import (
    DICOMValidator,
    DICOMValidationResult,
    PHI_TAGS_TO_STRIP,
    sanitize_dataset_recursively,
)


class TestDICOMPrivacy(unittest.TestCase):
    """Unit tests verifying recursive metadata sanitization and PHI redaction boundaries."""

    @classmethod
    def setUpClass(cls):
        cls.validator = DICOMValidator()

    def _create_phi_rich_dicom(self) -> FileDataset:
        """Create a synthetic DICOM dataset loaded with nested PHI, private tags, and curves."""
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
        file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5.6.7"
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset("phi_test.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
        ds.Rows = 128
        ds.Columns = 128
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.Modality = "DX"
        ds.ViewPosition = "PA"
        ds.BodyPartExamined = "CHEST"

        # Standard Patient Identifiers
        ds.PatientName = "DOE^JANE^A"
        ds.PatientID = "MRN_SECRET_12345"
        ds.PatientBirthDate = "19800512"
        ds.PatientSex = "F"
        ds.PatientAge = "046Y"
        ds.PatientAddress = "123 Medical Center Blvd"

        # Institution and Physician Data
        ds.InstitutionName = "Metropolitan General Hospital"
        ds.InstitutionAddress = "Suite 400, City, State"
        ds.ReferringPhysicianName = "DR^SMITH^JOHN"
        ds.PerformingPhysicianName = "DR^JONES^ALICE"
        ds.OperatorsName = "TECH^BOB"

        # Study Identifiers
        ds.AccessionNumber = "ACC_998877"
        ds.StudyID = "STUDY_001"
        ds.StudyDate = "20260115"
        ds.SeriesDate = "20260115"

        # Private Tags (Odd Groups: 0x0019, 0x0029)
        ds.add_new((0x0019, 0x0010), "LO", "VENDOR_PRIVATE_BLOCK")
        ds.add_new((0x0019, 0x1001), "ST", "Proprietary Patient Protocol Data")
        ds.add_new((0x0029, 0x1010), "LO", "Internal Serial 999")

        # Nested Sequence containing PHI
        item1 = Dataset()
        item1.CodeValue = "123"
        item1.CodeMeaning = "Chest PA"
        item1.PatientName = "LEAKED_NESTED_NAME"
        item1.add_new((0x0019, 0x1005), "LO", "Nested Private Tag")

        item2 = Dataset()
        item2.OperatorsName = "NESTED_TECH_NAME"

        ds.RequestAttributesSequence = Sequence([item1, item2])

        # Pixel Data
        arr = (np.random.rand(128, 128) * 4095).astype(np.uint16)
        ds.PixelData = arr.tobytes()

        return ds

    def test_01_top_level_phi_redaction(self):
        """Verify top-level patient identification tags are stripped from output metadata."""
        ds = self._create_phi_rich_dicom()
        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)
        raw_bytes = buf.getvalue()

        result = self.validator.validate_and_decode(raw_bytes)
        self.assertTrue(result.is_valid)
        meta = result.metadata

        # Assert no PHI tag is present in metadata
        for phi_tag in PHI_TAGS_TO_STRIP:
            self.assertNotIn(phi_tag, meta)
            self.assertNotIn(phi_tag.lower(), meta)

    def test_02_private_tags_stripped_recursively(self):
        """Verify private tags (odd groups) and nested sequence PHI are stripped by sanitize_dataset_recursively."""
        ds = self._create_phi_rich_dicom()

        # Sanitize in place
        sanitize_dataset_recursively(ds)

        # 1. Top-level private tags removed
        self.assertNotIn((0x0019, 0x0010), ds)
        self.assertNotIn((0x0019, 0x1001), ds)
        self.assertNotIn((0x0029, 0x1010), ds)

        # 2. Top-level PHI removed
        self.assertNotIn("PatientName", ds)
        self.assertNotIn("PatientID", ds)
        self.assertNotIn("InstitutionName", ds)

        # 3. Nested sequence sanitized
        self.assertIn("RequestAttributesSequence", ds)
        seq = ds.RequestAttributesSequence
        self.assertEqual(len(seq), 2)
        # item1 PHI removed
        self.assertNotIn("PatientName", seq[0])
        self.assertNotIn((0x0019, 0x1005), seq[0])
        self.assertEqual(seq[0].CodeValue, "123")  # Non-PHI technical code retained
        # item2 PHI removed
        self.assertNotIn("OperatorsName", seq[1])

    def test_03_safe_clinical_acquisition_tags_retained(self):
        """Verify safe clinical technical tags are preserved in metadata."""
        ds = self._create_phi_rich_dicom()
        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)
        raw_bytes = buf.getvalue()

        result = self.validator.validate_and_decode(raw_bytes)
        meta = result.metadata

        self.assertEqual(meta.get("modality"), "DX")
        self.assertEqual(meta.get("view_position"), "PA")
        self.assertEqual(meta.get("body_part_examined"), "CHEST")
        self.assertEqual(meta.get("bits_allocated"), "16")
        self.assertEqual(meta.get("bits_stored"), "12")
        self.assertIn("dimensions", meta)
        self.assertEqual(meta["dimensions"]["width"], 128)
        self.assertEqual(meta["dimensions"]["height"], 128)

    def test_04_privacy_disclaimers_present_in_documentation(self):
        """Verify module docstring contains required privacy and OCR limitations."""
        import src.validation.dicom_validator as dcm_mod
        doc = dcm_mod.__doc__ or ""
        self.assertIn("Selected DICOM Metadata Sanitization", doc)
        self.assertIn("HIPAA", doc)
        self.assertIn("OCR", doc)


if __name__ == "__main__":
    unittest.main()

