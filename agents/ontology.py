"""
L8 – Ontology Agent.

Maps clinical terms to standardised ontologies (**SNOMED CT** and
**ICD-10**) using the MIMIC-IV-Ext-CEKG CNM (Causal Network Model)
tools and the indexed collections.

Capabilities:

* Resolve free-text clinical terms → SNOMED CT concept IDs.
* Resolve free-text clinical terms → ICD-10 codes.
* Traverse SNOMED ``SCT_REL`` relationships (is-a, part-of).
* Annotate message payload with structured ontology mappings.
"""

from __future__ import annotations

from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage

logger = structlog.get_logger(__name__)


class OntologyAgent(BaseAgent):
    """L8: SNOMED / ICD mapping via CNM tools and MIMIC tables."""

    def __init__(self) -> None:
        super().__init__("L8_Ontology")

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Resolve clinical terms in the query to ontology codes.

        Reads ``payload.query``.

        Writes:
        * ``payload.ontology_icd`` – list of matched ICD codes.
        * ``payload.ontology_snomed`` – list of matched SNOMED concepts.
        * ``payload.ontology_relations`` – SNOMED relationship chains.
        """
        query = message.payload.get("query", "")
        self.log.info("ontology_start", query=query[:100])

        icd_matches = self._lookup_icd(query)
        snomed_matches = self._lookup_snomed(query)
        relations = self._traverse_relations(snomed_matches)

        message.payload["ontology_icd"] = icd_matches
        message.payload["ontology_snomed"] = snomed_matches
        message.payload["ontology_relations"] = relations

        self.log.info(
            "ontology_done",
            icd_count=len(icd_matches),
            snomed_count=len(snomed_matches),
            relation_count=len(relations),
        )
        return message

    # -- ICD lookup -------------------------------------------------------

    def _lookup_icd(self, query: str) -> list[dict[str, Any]]:
        """Find ICD-10 codes matching terms in *query*."""
        import re

        results: list[dict[str, Any]] = []

        try:
            icd_df = self.loader.load("ICD")
            # Search in ICD_Code_Title for query keywords
            # Accept short uppercase abbreviations (MI, PE, DVT, AKI)
            keywords = [
                w for w in query.lower().split()
                if (len(w) > 3 and w.isalpha()) or (len(w) >= 2 and w.isupper())
            ]
            if not keywords:
                return results

            pattern = "|".join(re.escape(kw) for kw in keywords[:8])

            if "ICD_Code_Title" in icd_df.columns:
                mask = icd_df["ICD_Code_Title"].astype(str).str.lower().str.contains(
                    pattern, na=False, regex=True
                )
                matched = icd_df[mask].head(15)
                for _, row in matched.iterrows():
                    results.append(
                        {
                            "icd_code": row.get("ICD_Code", ""),
                            "title": row.get("ICD_Code_Title", ""),
                            "version": row.get("ICD_Version", ""),
                            "citation": self._format_citation(
                                row.to_dict(), "ICD"
                            ),
                        }
                    )
        except Exception as exc:
            self.log.warning("ontology_icd_error", error=str(exc))

        return results

    # -- SNOMED lookup ----------------------------------------------------

    def _lookup_snomed(self, query: str) -> list[dict[str, Any]]:
        """Find SNOMED CT concepts matching terms in *query*."""
        import re

        results: list[dict[str, Any]] = []

        try:
            sct_df = self.loader.load("SCT_Node")
            # Accept short uppercase abbreviations (MI, PE, DVT, AKI)
            keywords = [
                w for w in query.lower().split()
                if (len(w) > 3 and w.isalpha()) or (len(w) >= 2 and w.isupper())
            ]
            if not keywords:
                return results

            pattern = "|".join(re.escape(kw) for kw in keywords[:8])

            # Search across description columns
            desc_col = None
            for col in ["SCT_DescriptionA_Type2", "SCT_DescriptionB_Type2"]:
                if col in sct_df.columns:
                    desc_col = col
                    break

            if desc_col:
                mask = sct_df[desc_col].astype(str).str.lower().str.contains(
                    pattern, na=False, regex=True
                )
                matched = sct_df[mask].head(15)
                for _, row in matched.iterrows():
                    results.append(
                        {
                            "sct_code": str(row.get("SCT_Code", "")),
                            "description": row.get(desc_col, ""),
                            "citation": self._format_citation(
                                row.to_dict(), "SNOMED"
                            ),
                        }
                    )
        except Exception as exc:
            self.log.warning("ontology_snomed_error", error=str(exc))

        # Also try vector search via SemanticMemory
        try:
            from memory.semantic_memory import get_semantic_memory

            sem = get_semantic_memory()
            hits = sem.query("mimic_snomed", query, top_k=5)
            for hit in hits:
                results.append(
                    {
                        "sct_code": hit.get("metadata", {}).get(
                            "SCT_Code", ""
                        ),
                        "description": hit.get("text", ""),
                        "citation": f"[SNOMED | vector search]",
                    }
                )
        except Exception as exc:
            self.log.warning("ontology_snomed_vector_error", error=str(exc))

        return results

    # -- SNOMED relationship traversal ------------------------------------

    def _traverse_relations(
        self,
        snomed_matches: list[dict[str, Any]],
        *,
        max_depth: int = 2,
    ) -> list[dict[str, Any]]:
        """Traverse SNOMED ``SCT_REL`` to find related concepts.

        Parameters
        ----------
        snomed_matches:
            List of matched SNOMED concepts (from ``_lookup_snomed``).
        max_depth:
            Maximum relationship hops.

        Returns
        -------
        list[dict]
            Each dict has ``source``, ``target``, ``relationship_type``.
        """
        relations: list[dict[str, Any]] = []
        if not snomed_matches:
            return relations

        try:
            rel_df = self.loader.load("SCT_REL")
            source_codes = {
                str(m.get("sct_code", ""))
                for m in snomed_matches
                if m.get("sct_code")
            }

            # Find direct relationships
            src_col = None
            for col in ["SCT_Code_Source", "SourceId", "SCT_Code"]:
                if col in rel_df.columns:
                    src_col = col
                    break

            if src_col is None:
                return relations

            mask = rel_df[src_col].astype(str).isin(source_codes)
            matched_rels = rel_df[mask].head(20)

            for _, row in matched_rels.iterrows():
                row_dict = row.to_dict()
                relations.append(
                    {
                        "source": str(row_dict.get(src_col, "")),
                        "target": str(
                            row_dict.get("SCT_Code_Target", "")
                            or row_dict.get("DestinationId", "")
                        ),
                        "relationship_type": str(
                            row_dict.get("RelationshipType", "")
                            or row_dict.get("TypeId", "")
                        ),
                    }
                )
        except Exception as exc:
            self.log.warning("ontology_relations_error", error=str(exc))

        return relations
