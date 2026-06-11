"""
VC Copilot – Knowledge Graph
Entity extraction + Neo4j storage + relationship queries.
"""

import re
import json
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class KGEntity:
    """A knowledge graph entity."""
    entity_id: str
    entity_type: str  # Company, Investor, Round, Market, Person
    name: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KGRelationship:
    """A knowledge graph relationship between entities."""
    from_id: str
    to_id: str
    relationship_type: str  # INVESTED_IN, RAISED, OPERATES_IN, COMPETES_WITH, LED_BY
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KGExtractionResult:
    """Result of entity extraction from a document."""
    doc_id: str
    company: str
    entities: List[KGEntity]
    relationships: List[KGRelationship]
    raw_extractions: Dict[str, Any]


class EntityExtractor:
    """
    Extracts structured entities from financial documents.
    Uses regex patterns + LLM-assisted extraction.
    """

    # Financial patterns
    REVENUE_PATTERN = re.compile(
        r'\$[\d,]+(?:\.\d+)?[MBK]?\s*(?:ARR|MRR|revenue|in revenue|annual|quarterly)',
        re.IGNORECASE
    )
    GROWTH_PATTERN = re.compile(
        r'(\d+(?:\.\d+)?%)\s*(?:YoY|year-over-year|annual|growth|increase)',
        re.IGNORECASE
    )
    FUNDING_PATTERN = re.compile(
        r'(?:Series [A-Z]|Seed|Pre-Seed|Growth|Bridge)\s*(?:round|funding)?[:\s]+\$[\d,]+(?:\.\d+)?[MBK]?',
        re.IGNORECASE
    )
    VALUATION_PATTERN = re.compile(
        r'\$[\d,]+(?:\.\d+)?[MBK]?\s*(?:post-money|pre-money|valuation)',
        re.IGNORECASE
    )
    INVESTOR_PATTERN = re.compile(
        r'(?:led by|co-investor|investors?|backed by)[:\s]+([A-Z][^.]*?)(?:\.|,|\n|and)',
        re.IGNORECASE
    )
    BURN_PATTERN = re.compile(
        r'(?:monthly burn|burn rate|burning)[:\s]+\$[\d,]+(?:\.\d+)?[MBK]?',
        re.IGNORECASE
    )
    RUNWAY_PATTERN = re.compile(
        r'(\d+(?:\.\d+)?)[- ]month(?:s)? runway',
        re.IGNORECASE
    )
    NRR_PATTERN = re.compile(r'NRR[:\s]+(\d+(?:\.\d+)?%)', re.IGNORECASE)
    GROSS_MARGIN_PATTERN = re.compile(
        r'gross margin[:\s]+(\d+(?:\.\d+)?%)', re.IGNORECASE
    )
    CAC_PATTERN = re.compile(
        r'CAC[:\s]+\$[\d,]+(?:\.\d+)?[MBK]?', re.IGNORECASE
    )
    LTV_PATTERN = re.compile(
        r'LTV[:\s]+\$[\d,]+(?:\.\d+)?[MBK]?', re.IGNORECASE
    )
    TAM_PATTERN = re.compile(
        r'TAM[:\s]+\$[\d,]+(?:\.\d+)?[MBK]?(?:\s+(?:by \d{4}|annually))?',
        re.IGNORECASE
    )

    def extract_from_text(self, text: str, doc_id: str, company: str) -> KGExtractionResult:
        """Extract entities and relationships from document text."""

        extractions = {}

        # Revenue
        revenue_matches = self.REVENUE_PATTERN.findall(text)
        extractions["revenue"] = revenue_matches[0] if revenue_matches else None

        # Growth rate
        growth_matches = self.GROWTH_PATTERN.findall(text)
        extractions["growth_rate"] = growth_matches[0] if growth_matches else None

        # Funding
        funding_matches = self.FUNDING_PATTERN.findall(text)
        extractions["funding_mentions"] = funding_matches[:3]

        # Valuation
        val_matches = self.VALUATION_PATTERN.findall(text)
        extractions["valuation"] = val_matches[0] if val_matches else None

        # Burn rate
        burn_matches = self.BURN_PATTERN.findall(text)
        extractions["burn_rate"] = burn_matches[0] if burn_matches else None

        # Runway
        runway_matches = self.RUNWAY_PATTERN.findall(text)
        extractions["runway_months"] = runway_matches[0] if runway_matches else None

        # NRR
        nrr_matches = self.NRR_PATTERN.findall(text)
        extractions["nrr"] = nrr_matches[0] if nrr_matches else None

        # Gross margin
        gm_matches = self.GROSS_MARGIN_PATTERN.findall(text)
        extractions["gross_margin"] = gm_matches[0] if gm_matches else None

        # TAM
        tam_matches = self.TAM_PATTERN.findall(text)
        extractions["tam"] = tam_matches[0] if tam_matches else None

        # Build entities
        entities = self._build_entities(company, doc_id, extractions, text)
        relationships = self._build_relationships(company, doc_id, extractions, text)

        return KGExtractionResult(
            doc_id=doc_id,
            company=company,
            entities=entities,
            relationships=relationships,
            raw_extractions=extractions,
        )

    def extract_from_dataset(self, dataset_record: Dict) -> KGExtractionResult:
        """Extract from structured dataset record (for seeding)."""
        company = dataset_record.get("company", "Unknown")
        doc_id = company.lower().replace(" ", "_")
        doc_text = dataset_record.get("document_text", "")
        entities_data = dataset_record.get("entities", {})

        extractions = {
            "revenue": entities_data.get("revenue"),
            "growth_rate": entities_data.get("growth_rate"),
            "investors_list": entities_data.get("investors", []),
            "funding_round": entities_data.get("funding_round"),
            "risks": entities_data.get("risks", []),
            "industry": dataset_record.get("industry"),
        }

        entities = []
        relationships = []

        # Company entity
        entities.append(KGEntity(
            entity_id=doc_id,
            entity_type="Company",
            name=company,
            properties={
                "industry": dataset_record.get("industry", ""),
                "revenue": extractions["revenue"] or "",
                "growth_rate": extractions["growth_rate"] or "",
                "funding_round": extractions["funding_round"] or "",
            }
        ))

        # Investor entities + relationships
        for investor in extractions.get("investors_list", []):
            investor_id = investor.lower().replace(" ", "_").replace("(", "").replace(")", "")
            entities.append(KGEntity(
                entity_id=investor_id,
                entity_type="Investor",
                name=investor,
                properties={}
            ))
            relationships.append(KGRelationship(
                from_id=investor_id,
                to_id=doc_id,
                relationship_type="INVESTED_IN",
                properties={"round": extractions["funding_round"] or ""}
            ))

        # Industry entity
        if dataset_record.get("industry"):
            industry_id = dataset_record["industry"].lower().replace(" ", "_").replace("/", "_")
            entities.append(KGEntity(
                entity_id=industry_id,
                entity_type="Industry",
                name=dataset_record["industry"],
                properties={}
            ))
            relationships.append(KGRelationship(
                from_id=doc_id,
                to_id=industry_id,
                relationship_type="OPERATES_IN",
                properties={}
            ))

        # Risk entities
        for i, risk in enumerate(extractions.get("risks", [])[:5]):
            risk_id = f"{doc_id}_risk_{i}"
            entities.append(KGEntity(
                entity_id=risk_id,
                entity_type="Risk",
                name=risk[:100],
                properties={"company": company}
            ))
            relationships.append(KGRelationship(
                from_id=doc_id,
                to_id=risk_id,
                relationship_type="HAS_RISK",
                properties={}
            ))

        return KGExtractionResult(
            doc_id=doc_id,
            company=company,
            entities=entities,
            relationships=relationships,
            raw_extractions=extractions,
        )

    def _build_entities(self, company: str, doc_id: str, extractions: Dict, text: str) -> List[KGEntity]:
        entities = [
            KGEntity(
                entity_id=doc_id,
                entity_type="Company",
                name=company,
                properties={k: v for k, v in extractions.items() if v},
            )
        ]
        return entities

    def _build_relationships(self, company: str, doc_id: str, extractions: Dict, text: str) -> List[KGRelationship]:
        return []


class KnowledgeGraphStore:
    """
    Neo4j-backed knowledge graph store.
    Falls back to in-memory graph if Neo4j is unavailable.
    """

    def __init__(self):
        from backend.utils.config import settings
        self.settings = settings
        self._driver = None
        self._use_neo4j = settings.NEO4J_ENABLED
        # In-memory fallback
        self._memory_graph: Dict[str, Any] = {
            "entities": {},
            "relationships": [],
        }

    def _get_driver(self):
        if not self._use_neo4j:
            return None
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
                self._driver = GraphDatabase.driver(
                    self.settings.NEO4J_URI,
                    auth=(self.settings.NEO4J_USER, self.settings.NEO4J_PASSWORD),
                )
                logger.info("Neo4j connection established")
            except Exception as e:
                logger.warning(f"Neo4j connection failed ({e}), using in-memory graph")
                self._use_neo4j = False
        return self._driver

    def store_extraction(self, extraction: KGExtractionResult) -> Dict[str, int]:
        """Store extracted entities and relationships in the graph."""
        stored = {"entities": 0, "relationships": 0}

        if self._use_neo4j and self._get_driver():
            stored = self._store_neo4j(extraction)
        else:
            stored = self._store_memory(extraction)

        return stored

    def _store_memory(self, extraction: KGExtractionResult) -> Dict[str, int]:
        """Store in in-memory graph (fallback)."""
        for entity in extraction.entities:
            self._memory_graph["entities"][entity.entity_id] = {
                "type": entity.entity_type,
                "name": entity.name,
                "properties": entity.properties,
            }

        for rel in extraction.relationships:
            self._memory_graph["relationships"].append({
                "from": rel.from_id,
                "to": rel.to_id,
                "type": rel.relationship_type,
                "properties": rel.properties,
            })

        return {
            "entities": len(extraction.entities),
            "relationships": len(extraction.relationships),
        }

    def _store_neo4j(self, extraction: KGExtractionResult) -> Dict[str, int]:
        """Store in Neo4j."""
        driver = self._get_driver()
        with driver.session() as session:
            # Create entities
            for entity in extraction.entities:
                session.run(
                    f"MERGE (n:{entity.entity_type} {{entity_id: $id}}) "
                    "SET n.name = $name, n.properties = $props",
                    id=entity.entity_id,
                    name=entity.name,
                    props=json.dumps(entity.properties),
                )

            # Create relationships
            for rel in extraction.relationships:
                session.run(
                    f"MATCH (a {{entity_id: $from_id}}) "
                    f"MATCH (b {{entity_id: $to_id}}) "
                    f"MERGE (a)-[r:{rel.relationship_type}]->(b) "
                    "SET r.properties = $props",
                    from_id=rel.from_id,
                    to_id=rel.to_id,
                    props=json.dumps(rel.properties),
                )

        return {
            "entities": len(extraction.entities),
            "relationships": len(extraction.relationships),
        }

    def query_company(self, company_name: str) -> Dict[str, Any]:
        """Query all information about a company from the graph."""
        company_id = company_name.lower().replace(" ", "_")

        if not self._use_neo4j:
            return self._query_memory_company(company_id)

        try:
            with self._get_driver().session() as session:
                result = session.run(
                    "MATCH (c:Company {entity_id: $id}) "
                    "OPTIONAL MATCH (i:Investor)-[:INVESTED_IN]->(c) "
                    "OPTIONAL MATCH (c)-[:OPERATES_IN]->(ind:Industry) "
                    "OPTIONAL MATCH (c)-[:HAS_RISK]->(r:Risk) "
                    "RETURN c, collect(i) as investors, collect(ind) as industries, collect(r) as risks",
                    id=company_id,
                )
                record = result.single()
                if not record:
                    return {"error": f"Company '{company_name}' not found in graph"}

                return {
                    "company": dict(record["c"]),
                    "investors": [dict(i) for i in record["investors"]],
                    "industries": [dict(ind) for ind in record["industries"]],
                    "risks": [dict(r) for r in record["risks"]],
                }
        except Exception as e:
            logger.error(f"Neo4j query failed: {e}")
            return self._query_memory_company(company_id)

    def _query_memory_company(self, company_id: str) -> Dict[str, Any]:
        entity = self._memory_graph["entities"].get(company_id)
        if not entity:
            return {"error": f"Company '{company_id}' not found"}

        investors = []
        industries = []
        risks = []

        for rel in self._memory_graph["relationships"]:
            if rel["from"] == company_id:
                target = self._memory_graph["entities"].get(rel["to"])
                if target:
                    if rel["type"] == "OPERATES_IN":
                        industries.append(target)
                    elif rel["type"] == "HAS_RISK":
                        risks.append(target)
            elif rel["to"] == company_id and rel["type"] == "INVESTED_IN":
                source = self._memory_graph["entities"].get(rel["from"])
                if source:
                    investors.append(source)

        return {
            "company": {"entity_id": company_id, "name": entity["name"], **entity["properties"]},
            "investors": investors,
            "industries": industries,
            "risks": risks,
        }

    def get_all_companies(self) -> List[Dict]:
        """Get all companies in the graph."""
        if not self._use_neo4j:
            return [
                {"entity_id": eid, "name": e["name"], **e.get("properties", {})}
                for eid, e in self._memory_graph["entities"].items()
                if e["type"] == "Company"
            ]

        try:
            with self._get_driver().session() as session:
                result = session.run("MATCH (c:Company) RETURN c")
                return [dict(r["c"]) for r in result]
        except Exception as e:
            logger.error(f"Neo4j query failed: {e}")
            return []

    def get_graph_stats(self) -> Dict:
        """Return statistics about the knowledge graph."""
        if not self._use_neo4j:
            entity_types = {}
            for entity in self._memory_graph["entities"].values():
                t = entity["type"]
                entity_types[t] = entity_types.get(t, 0) + 1

            rel_types = {}
            for rel in self._memory_graph["relationships"]:
                t = rel["type"]
                rel_types[t] = rel_types.get(t, 0) + 1

            return {
                "storage": "in-memory",
                "total_entities": len(self._memory_graph["entities"]),
                "total_relationships": len(self._memory_graph["relationships"]),
                "entity_types": entity_types,
                "relationship_types": rel_types,
            }

        return {"storage": "neo4j", "uri": self.settings.NEO4J_URI}

    def close(self):
        if self._driver:
            self._driver.close()
