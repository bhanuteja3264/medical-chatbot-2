"""
Tests for all new Features.txt modules.

Covers: WearableSensorProcessor, ABHAManager, ExplainabilityEngine,
KnowledgeGapDetector, RecommendationEngine, ContextAnalysisEngine,
FHIRClient, AuthManager, and new API routes/schemas.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import uuid

import pytest

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# =========================================================================
# 1. WearableSensorProcessor tests
# =========================================================================


class TestWearableSensorProcessor:
    """Tests for multimodal.wearable_processor."""

    def _make(self):
        from multimodal.wearable_processor import WearableSensorProcessor
        return WearableSensorProcessor()

    def test_hrv_normal(self):
        proc = self._make()
        # Normal RR intervals around 800ms (75 bpm)
        rr = [800 + (i % 5) * 10 for i in range(100)]
        result = proc.analyze_hrv(rr)
        assert result.mean_hr_bpm > 0
        assert result.sdnn_ms >= 0
        assert result.rmssd_ms >= 0
        assert 0 <= result.pnn50_pct <= 100
        assert len(result.interpretation) > 0  # free-text interpretation

    def test_hrv_too_short(self):
        proc = self._make()
        result = proc.analyze_hrv([800, 810])
        assert "insufficient" in result.interpretation.lower() or result.sdnn == 0

    def test_eda_analysis(self):
        proc = self._make()
        # Simulate EDA values with some peaks
        eda = [2.0 + (0.5 if i % 20 == 0 else 0.0) for i in range(200)]
        result = proc.analyze_eda(eda)
        assert result.mean_scl_us > 0
        assert result.stress_index >= 0

    def test_trend_analysis(self):
        proc = self._make()
        # Increasing trend
        daily = [60 + i * 2 for i in range(14)]
        trend = proc.analyze_trend(daily)
        assert trend.slope > 0

    def test_csv_loader(self):
        proc = self._make()
        # Create temp CSV
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("rr_ms\n800\n810\n790\n805\n815\n795\n800\n810\n790\n805\n")
            f.write("815\n795\n800\n810\n790\n805\n815\n795\n800\n810\n")
            path = f.name
        try:
            data = proc.load_rr_from_csv(path)
            assert len(data) == 20
            assert all(isinstance(v, float) for v in data)
        finally:
            os.unlink(path)

    def test_json_loader(self):
        proc = self._make()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"rr_intervals": [800, 810, 790, 805, 815]}, f)
            path = f.name
        try:
            data = proc.load_from_json(path)
            assert "rr_intervals" in data
            assert len(data["rr_intervals"]) == 5
        finally:
            os.unlink(path)


# =========================================================================
# 2. ABHAManager tests
# =========================================================================


class TestABHAManager:
    """Tests for core.abha_manager."""

    def _make(self):
        from core.abha_manager import ABHAManager
        with tempfile.TemporaryDirectory() as d:
            mgr = ABHAManager(persist_dir=d)
            yield mgr

    def test_generate_abha_id(self):
        from core.abha_manager import ABHAManager
        mgr = ABHAManager(persist_dir=tempfile.mkdtemp())
        abha_id = mgr.generate_abha_id()
        # Format: XX-XXXX-XXXX-XXX (dashes present, digits only when stripped)
        raw = abha_id.replace("-", "")
        assert raw.isdigit()
        assert len(raw) >= 12  # at least 12 digits
        valid, msg = mgr.validate_abha_id(abha_id)
        assert valid, msg

    def test_register_patient(self):
        from core.abha_manager import ABHAManager
        mgr = ABHAManager(persist_dir=tempfile.mkdtemp())
        profile = mgr.register_patient(
            display_name="Test Patient",
            date_of_birth="1990-01-15",
            gender="male",
        )
        assert profile.abha_id
        assert profile.display_name == "Test Patient"
        assert mgr.get_profile(profile.abha_id) is not None

    def test_consent_management(self):
        from core.abha_manager import ABHAManager
        mgr = ABHAManager(persist_dir=tempfile.mkdtemp())
        profile = mgr.register_patient(
            display_name="Consent Test", date_of_birth="1985-06-20", gender="female"
        )
        aid = profile.abha_id

        # No consent initially
        assert not mgr.check_consent(aid)

        # Grant consent
        mgr.grant_consent(aid)
        assert mgr.check_consent(aid)

        # Revoke consent
        mgr.revoke_consent(aid)
        assert not mgr.check_consent(aid)

    def test_health_records(self):
        from core.abha_manager import ABHAManager
        mgr = ABHAManager(persist_dir=tempfile.mkdtemp())
        profile = mgr.register_patient(
            display_name="Record Test", date_of_birth="2000-03-10", gender="male"
        )
        aid = profile.abha_id

        record = mgr.add_health_record(
            abha_id=aid,
            record_type="conversation",
            summary="Hypertension discussion",
            data={"icd_code": "I10"},
        )
        assert record.record_id
        assert record.record_type == "conversation"

        records = mgr.get_health_records(aid)
        assert len(records) == 1

        # Filter by type
        lab_records = mgr.get_health_records(aid, record_type="lab_report")
        assert len(lab_records) == 0

    def test_search_patients(self):
        from core.abha_manager import ABHAManager
        mgr = ABHAManager(persist_dir=tempfile.mkdtemp())
        mgr.register_patient(display_name="Alice Smith", date_of_birth="1990-01-01", gender="female")
        mgr.register_patient(display_name="Bob Jones", date_of_birth="1985-01-01", gender="male")

        results = mgr.search_patients("alice")
        assert len(results) == 1
        assert results[0].display_name == "Alice Smith"

        results = mgr.search_patients("Bob")
        assert len(results) == 1

    def test_validate_abha_id_invalid(self):
        from core.abha_manager import ABHAManager
        mgr = ABHAManager(persist_dir=tempfile.mkdtemp())
        valid, _ = mgr.validate_abha_id("12345")  # too short
        assert not valid
        valid2, _ = mgr.validate_abha_id("abcdefghijklmn")  # not digits
        assert not valid2


# =========================================================================
# 3. ExplainabilityEngine tests
# =========================================================================


class TestExplainabilityEngine:
    """Tests for agents.explainability."""

    def _make(self):
        from agents.explainability import ExplainabilityEngine
        return ExplainabilityEngine()

    def _sample_state(self):
        return {
            "raw_query": "What causes chest pain?",
            "final_response": "Chest pain can be caused by cardiac, pulmonary, or musculoskeletal conditions.",
            "confidence": 0.85,
            "intent": "educational",
            "node_trace": ["input_guard", "context_retrieval", "abductive_reasoning", "deliver"],
            "hypotheses": [
                {"name": "Cardiac", "probability": 0.4},
                {"name": "Pulmonary", "probability": 0.3},
            ],
            "specialist_results": {"cardiology": {"finding": "consider ACS workup"}},
            "ontology_results": [{"code": "R07.9", "description": "Chest pain, unspecified"}],
            "mcp_results": {"drug_interactions": []},
        }

    def test_generate_report(self):
        engine = self._make()
        state = self._sample_state()
        report = engine.generate_report(state)
        assert report.query == "What causes chest pain?"
        assert report.reasoning_chain is not None
        assert report.confidence_breakdown is not None

    def test_report_to_dict(self):
        engine = self._make()
        state = self._sample_state()
        report = engine.generate_report(state)
        d = engine.report_to_dict(report)
        assert isinstance(d, dict)
        assert "query" in d
        assert "evidence_summary" in d
        assert "patient_friendly_summary" in d

    def test_empty_state(self):
        engine = self._make()
        report = engine.generate_report({})
        assert report is not None
        d = engine.report_to_dict(report)
        assert isinstance(d, dict)


# =========================================================================
# 4. KnowledgeGapDetector tests
# =========================================================================


class TestKnowledgeGapDetector:
    """Tests for agents.knowledge_gap_detector."""

    def _make(self):
        from agents.knowledge_gap_detector import KnowledgeGapDetector
        return KnowledgeGapDetector(persist_dir=tempfile.mkdtemp())

    def test_analyze_interaction(self):
        detector = self._make()
        state = {
            "raw_query": "What is the treatment for diabetes?",
            "final_response": "I'm not sure about the specific treatment.",
            "confidence": 0.3,
            "node_trace": ["input_guard", "deliver"],
        }
        gaps = detector.analyze_interaction(state)
        assert isinstance(gaps, list)

    def test_coverage_report(self):
        detector = self._make()
        report = detector.generate_coverage_report()
        assert report.total_queries_analyzed >= 0
        assert isinstance(report.well_covered_domains, list)
        assert 0 <= report.low_confidence_pct <= 100

    def test_domain_classification(self):
        detector = self._make()
        state = {"raw_query": "chest pain cardiac arrhythmia"}
        domain = detector._classify_domain("chest pain cardiac arrhythmia", state)
        assert domain == "cardiology"

    def test_get_gaps_filter(self):
        detector = self._make()
        # Analyze a few interactions to populate gaps
        for q in [
            "What causes headache?",
            "Treatment for diabetes mellitus",
            "Kidney failure stages",
        ]:
            detector.analyze_interaction({
                "raw_query": q,
                "final_response": "Uncertain.",
                "confidence": 0.2,
                "node_trace": ["deliver"],
            })

        # Should have some gaps from low confidence responses
        all_gaps = detector.get_gaps()
        assert isinstance(all_gaps, list)


# =========================================================================
# 5. RecommendationEngine tests
# =========================================================================


class TestRecommendationEngine:
    """Tests for agents.recommendation_engine."""

    def _make(self):
        from agents.recommendation_engine import RecommendationEngine
        return RecommendationEngine()

    def test_generate_recommendations(self):
        engine = self._make()
        state = {
            "raw_query": "Patient has fever and increased heart rate",
            "final_response": "Consider sepsis evaluation.",
            "confidence": 0.7,
            "hypotheses": [
                {"name": "Sepsis", "probability": 0.6, "icd_codes": ["A41.9"]},
            ],
            "specialist_results": {},
            "ontology_results": [{"code": "A41.9", "description": "Sepsis"}],
        }
        rec_set = engine.generate_recommendations(state)
        assert rec_set is not None
        d = engine.rec_set_to_dict(rec_set)
        assert isinstance(d, dict)
        assert "recommendations" in d or "recommendation_count" in d

    def test_screening_recommendations(self):
        engine = self._make()
        state = {
            "raw_query": "general checkup for 55 year old male",
            "final_response": "Recommend age-appropriate screening.",
            "confidence": 0.8,
            "patient_demographics": {"age": 55, "gender": "male"},
        }
        rec_set = engine.generate_recommendations(state)
        d = engine.rec_set_to_dict(rec_set)
        assert isinstance(d, dict)

    def test_empty_state(self):
        engine = self._make()
        rec_set = engine.generate_recommendations({})
        d = engine.rec_set_to_dict(rec_set)
        assert isinstance(d, dict)


# =========================================================================
# 6. ContextAnalysisEngine tests
# =========================================================================


class TestContextAnalysisEngine:
    """Tests for agents.context_analysis."""

    def _make(self):
        from agents.context_analysis import ContextAnalysisEngine
        return ContextAnalysisEngine()

    def test_analyze_symptoms(self):
        engine = self._make()
        result = engine.analyze(
            query="I have severe chest pain that started 2 hours ago, radiating to my left arm"
        )
        assert result is not None
        assert len(result.symptoms) > 0
        # Should detect chest pain
        symptom_names = [s.symptom for s in result.symptoms]
        assert any("chest pain" in s.lower() for s in symptom_names)

    def test_urgency_assessment(self):
        engine = self._make()
        result = engine.analyze(
            query="severe chest pain with difficulty breathing and sweating"
        )
        assert result.clinical_urgency in ("routine", "moderate", "urgent", "emergent")

    def test_result_to_dict(self):
        engine = self._make()
        result = engine.analyze(query="mild headache for 3 days")
        d = engine.result_to_dict(result)
        assert isinstance(d, dict)
        assert "symptoms" in d
        assert "clinical_urgency" in d

    def test_empty_query(self):
        engine = self._make()
        result = engine.analyze(query="")
        d = engine.result_to_dict(result)
        assert isinstance(d, dict)

    def test_wearable_integration(self):
        engine = self._make()
        wearable = {
            "hrv": {"rmssd": 15, "sdnn": 20, "risk_flags": ["low_hrv"]},
            "eda": {"stress_index": 0.8},
        }
        result = engine.analyze(
            query="feeling anxious and stressed",
            wearable_data=wearable,
        )
        d = engine.result_to_dict(result)
        assert isinstance(d, dict)


# =========================================================================
# 7. AuthManager tests
# =========================================================================


class TestAuthManager:
    """Tests for core.auth."""

    def _make(self):
        from core.auth import AuthManager
        return AuthManager()

    def test_register_user(self):
        auth = self._make()
        result = auth.register_user("testuser@example.com", "securepass123", role="clinician")
        assert "user_id" in result
        assert "api_key" in result

    def test_duplicate_registration(self):
        auth = self._make()
        auth.register_user("dup@example.com", "password123")
        with pytest.raises(ValueError, match="already registered"):
            auth.register_user("dup@example.com", "password456")

    def test_authenticate_success(self):
        auth = self._make()
        auth.register_user("login@example.com", "mypassword")
        tokens = auth.authenticate("login@example.com", "mypassword")
        assert tokens is not None
        assert "access_token" in tokens
        assert "refresh_token" in tokens

    def test_authenticate_failure(self):
        auth = self._make()
        auth.register_user("user1@example.com", "correctpassword")
        tokens = auth.authenticate("user1@example.com", "wrongpassword")
        assert tokens is None

    def test_token_validation(self):
        auth = self._make()
        auth.register_user("token@example.com", "pass123")
        tokens = auth.authenticate("token@example.com", "pass123")
        payload = auth.validate_token(tokens["access_token"])
        assert payload is not None
        assert payload.email == "token@example.com"

    def test_token_refresh(self):
        auth = self._make()
        auth.register_user("refresh@example.com", "pass456")
        tokens = auth.authenticate("refresh@example.com", "pass456")
        new_tokens = auth.refresh_access_token(tokens["refresh_token"])
        assert new_tokens is not None
        assert isinstance(new_tokens, dict)
        assert "access_token" in new_tokens
        assert "refresh_token" in new_tokens
        # Rotated: new refresh token should differ from old
        assert new_tokens["refresh_token"] != tokens["refresh_token"]

    def test_permission_check(self):
        auth = self._make()
        assert auth.check_permission("physician", "chat")
        assert auth.check_permission("physician", "view_patients")
        # Physician should not have system management
        assert not auth.check_permission("physician", "manage_system")

    def test_consent_management(self):
        auth = self._make()
        auth.grant_consent("patient1", "data_processing", "system")
        assert auth.check_consent("patient1", "data_processing")
        auth.revoke_consent("patient1", "data_processing")
        assert not auth.check_consent("patient1", "data_processing")

    def test_api_key_authentication(self):
        auth = self._make()
        result = auth.register_user("api@example.com", "pass")
        api_key = result["api_key"]
        payload = auth.authenticate_api_key(api_key)
        assert payload is not None
        assert payload.email == "api@example.com"


# =========================================================================
# 8. FHIRClient tests
# =========================================================================


class TestFHIRClient:
    """Tests for integrations.ehr_fhir (offline / mock tests)."""

    def _make(self):
        from integrations.ehr_fhir import FHIRClient, FHIRServerConfig
        config = FHIRServerConfig(
            base_url="http://localhost:8080/fhir",
            auth_type="bearer",
            token="test-token",
        )
        return FHIRClient(config)

    def test_parse_patient(self):
        from integrations.ehr_fhir import FHIRClient, FHIRServerConfig
        client = self._make()
        resource = {
            "resourceType": "Patient",
            "id": "123",
            "name": [{"family": "Smith", "given": ["John"]}],
            "gender": "male",
            "birthDate": "1990-05-15",
        }
        patient = client._parse_patient(resource)
        assert patient.id == "123"
        assert "Smith" in patient.name
        assert patient.gender == "male"
        assert patient.birth_date == "1990-05-15"

    def test_parse_condition(self):
        client = self._make()
        resource = {
            "resourceType": "Condition",
            "id": "c1",
            "code": {
                "coding": [{"system": "http://snomed.info/sct", "code": "38341003", "display": "Hypertension"}],
                "text": "Hypertension",
            },
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2020-01-15",
        }
        condition = client._parse_condition(resource)
        assert condition.code == "38341003"
        assert "Hypertension" in condition.display
        assert condition.clinical_status == "active"

    def test_parse_observation(self):
        client = self._make()
        resource = {
            "resourceType": "Observation",
            "id": "o1",
            "code": {
                "coding": [{"code": "8480-6", "display": "Systolic BP"}],
            },
            "valueQuantity": {"value": 120, "unit": "mmHg"},
            "effectiveDateTime": "2024-01-01",
            "status": "final",
        }
        obs = client._parse_observation(resource)
        assert obs.code == "8480-6"
        assert obs.value == "120"  # stored as string
        assert obs.unit == "mmHg"

    def test_parse_medication(self):
        client = self._make()
        resource = {
            "resourceType": "MedicationRequest",
            "id": "m1",
            "medicationCodeableConcept": {
                "coding": [{"code": "197361", "display": "Lisinopril 10mg"}],
                "text": "Lisinopril 10mg",
            },
            "status": "active",
            "dosage": [{"text": "Take once daily"}],
        }
        med = client._parse_medication(resource)
        assert med.code == "197361"
        assert "Lisinopril" in med.display
        assert med.status == "active"

    def test_hl7v2_parsing(self):
        client = self._make()
        # Simple HL7v2 ADT message
        msg = (
            "MSH|^~\\&|EPIC|HOSPITAL|SYSTEM|DEST|20240101120000||ADT^A01|MSG001|P|2.5\r"
            "PID|1||12345^^^MRN||Smith^John||19900515|M\r"
            "PV1|1|I|ICU^101^A|||||||MED|||||||1234567890|||||||||||||||||||||||||20240101\r"
        )
        parsed = client.parse_hl7v2_message(msg)
        assert parsed is not None
        assert "message_type" in parsed or "segments" in parsed

    def test_normalize_to_pipeline(self):
        from integrations.ehr_fhir import FHIRClient, EHRImportResult, FHIRPatient
        client = self._make()
        import_result = EHRImportResult(
            patient=FHIRPatient(
                id="123",
                name="John Smith",
                gender="male",
                birth_date="1990-05-15",
            ),
            conditions=[],
            observations=[],
            medications=[],
        )
        pipeline_data = client.normalize_to_pipeline(import_result)
        assert isinstance(pipeline_data, dict)
        assert "ehr_patient" in pipeline_data


# =========================================================================
# 9. API Schemas tests
# =========================================================================


class TestAPISchemas:
    """Test new Pydantic models validate correctly."""

    def test_chat_response_new_fields(self):
        from api.schemas import ChatResponse
        resp = ChatResponse(
            trace_id="t1",
            session_id="s1",
            response="test response",
            explainability_report={"evidence": []},
            recommendations={"early_detection": []},
            knowledge_gaps=[{"domain": "cardiology"}],
            context_analysis={"symptoms": []},
        )
        assert resp.explainability_report == {"evidence": []}
        assert len(resp.knowledge_gaps) == 1

    def test_auth_schemas(self):
        from api.schemas import AuthRegisterRequest, AuthLoginRequest, AuthTokenResponse
        # Password must have uppercase, lowercase, digit, special char
        reg = AuthRegisterRequest(username="test", password="P@ssword1!", role="physician")
        # Physician and clinician are both valid self-registration roles
        assert reg.role == "physician"
        reg2 = AuthRegisterRequest(username="test2", password="P@ssword1!", role="clinician")
        assert reg2.role == "clinician"

        login = AuthLoginRequest(username="test", password="pass")
        assert login.username == "test"

        token = AuthTokenResponse(access_token="abc", refresh_token="def")
        assert token.token_type == "bearer"

    def test_abha_schemas(self):
        from api.schemas import ABHARegisterRequest, ABHAPatientResponse, ConsentRequest
        reg = ABHARegisterRequest(name="Test", date_of_birth="2000-01-01", gender="male")
        assert reg.name == "Test"
        assert reg.gender.value == "male"

        consent = ConsentRequest(purpose="treatment", grant=True)
        assert consent.granted_to == "system"

    def test_upload_schema(self):
        from api.schemas import FileUploadResponse
        resp = FileUploadResponse(
            filename="test.jpg",
            content_type="image/jpeg",
            analysis={"findings": ["normal"]},
        )
        assert resp.status == "processed"

    def test_analytics_schemas(self):
        from api.schemas import KnowledgeGapSummary, CoverageReportResponse
        gaps = KnowledgeGapSummary(
            total_gaps=5,
            by_severity={"high": 2, "medium": 3},
            by_domain={"cardiology": 3, "neurology": 2},
        )
        assert gaps.total_gaps == 5

        coverage = CoverageReportResponse(
            total_interactions=100,
            domains_covered=["cardiology"],
            coverage_percentage=85.5,
        )
        assert coverage.coverage_percentage == 85.5


# =========================================================================
# 10. DB model test (ABHA field)
# =========================================================================


class TestDBModelABHA:
    """Test that Patient model has the new ABHA fields."""

    def test_patient_has_abha_id_column(self):
        from db.models import Patient
        columns = {c.name for c in Patient.__table__.columns}
        assert "abha_id" in columns
        assert "date_of_birth" in columns
        assert "gender" in columns


# =========================================================================
# Run
# =========================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
