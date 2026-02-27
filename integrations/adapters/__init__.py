"""
Integration adapters for external dependency repos.

Each adapter wraps a cloned repo from ``deps/`` and exposes a clean
Python interface that the rest of the codebase can consume.  Every
adapter falls back gracefully to the existing self-built implementation
when the external dependency is unavailable.

Adapters
--------
* :class:`MedicalMCPAdapter` – FDA/PubMed/WHO tools via ``deps/medical-mcp``
* :class:`OpenMemoryAdapter` – episodic memory via ``deps/OpenMemory``
* :class:`MemOSAdapter` – ML memory lifecycle via ``deps/MemOS``
* :class:`SimpleMemAdapter` – hybrid retrieval via ``deps/SimpleMem``
* :class:`AgentKitAdapter` – DAG agent workflows via ``deps/AgentKit``
* :class:`MemvidAdapter` – memory capsules via ``deps/memvid``
* :class:`PixelsAdapter` – DICOM processing via ``deps/pixels``
* :class:`OpenBiomedVidAdapter` – video QA via ``deps/OpenBiomedVid``
* :class:`DocOwlAdapter` – document VQA via ``deps/mPLUG-DocOwl``
* :class:`OpenSpecValidator` – contract validation via ``deps/OpenSpec``
* :class:`ReasoningPatterns` – curated patterns from ``deps/Awesome-Agentic-Reasoning``
"""

from integrations.adapters.medical_mcp_adapter import MedicalMCPAdapter
from integrations.adapters.open_memory_adapter import OpenMemoryAdapter
from integrations.adapters.memos_adapter import MemOSAdapter
from integrations.adapters.simplemem_adapter import SimpleMemAdapter
from integrations.adapters.agentkit_adapter import AgentKitAdapter
from integrations.adapters.memvid_adapter import MemvidAdapter
from integrations.adapters.pixels_adapter import PixelsAdapter
from integrations.adapters.openbiomedvid_adapter import OpenBiomedVidAdapter
from integrations.adapters.docowl_adapter import DocOwlAdapter
from integrations.adapters.openspec_validator import OpenSpecValidator
from integrations.adapters.reasoning_patterns import ReasoningPatterns

__all__ = [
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
