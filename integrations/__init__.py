"""EHR/FHIR integration package + external dependency adapters."""

from integrations.ehr_fhir import (
    FHIRClient,
    FHIRServerConfig,
    FHIRPatient,
    FHIRCondition,
    FHIRObservation,
    FHIRMedication,
    EHRImportResult,
)
from integrations.adapters import (
    MedicalMCPAdapter,
    OpenMemoryAdapter,
    MemOSAdapter,
    SimpleMemAdapter,
    AgentKitAdapter,
    MemvidAdapter,
    PixelsAdapter,
    OpenBiomedVidAdapter,
    DocOwlAdapter,
    OpenSpecValidator,
    ReasoningPatterns,
)

__all__ = [
    # FHIR
    "FHIRClient",
    "FHIRServerConfig",
    "FHIRPatient",
    "FHIRCondition",
    "FHIRObservation",
    "FHIRMedication",
    "EHRImportResult",
    # External adapters
    "MedicalMCPAdapter",
    "OpenMemoryAdapter",
    "MemOSAdapter",
    "SimpleMemAdapter",
    "AgentKitAdapter",
    "MemvidAdapter",
    "PixelsAdapter",
    "OpenBiomedVidAdapter",
    "DocOwlAdapter",
    "OpenSpecValidator",
    "ReasoningPatterns",
]
