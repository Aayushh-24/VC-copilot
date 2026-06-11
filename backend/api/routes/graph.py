"""
VC Copilot – Knowledge Graph API Route
POST /graph-query – Query the knowledge graph for entity relationships.
"""

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter()

_kg_store = None


def get_kg():
    global _kg_store
    if _kg_store is None:
        from backend.graph.knowledge_graph import KnowledgeGraphStore
        _kg_store = KnowledgeGraphStore()
    return _kg_store


class GraphQueryRequest(BaseModel):
    query_type: str  # company | investor | all_companies | stats | industry
    entity_name: Optional[str] = None


@router.post("")
async def graph_query(request: GraphQueryRequest):
    """
    Query the knowledge graph.
    
    - query_type=company: Get all info about a company
    - query_type=investor: Get all companies an investor has backed
    - query_type=all_companies: List all companies in the graph
    - query_type=stats: Get graph statistics
    - query_type=industry: Filter companies by industry
    """
    try:
        kg = get_kg()

        if request.query_type == "company":
            if not request.entity_name:
                raise HTTPException(status_code=400, detail="entity_name required for company query")
            return kg.query_company(request.entity_name)

        elif request.query_type == "all_companies":
            companies = kg.get_all_companies()
            return {"companies": companies, "total": len(companies)}

        elif request.query_type == "stats":
            return kg.get_graph_stats()

        elif request.query_type == "investor":
            if not request.entity_name:
                raise HTTPException(status_code=400, detail="entity_name required for investor query")
            # Find all companies this investor has backed
            all_companies = kg.get_all_companies()
            backed = []
            for company in all_companies:
                details = kg.query_company(company.get("name", ""))
                investors = details.get("investors", [])
                investor_names = [i.get("name", "") for i in investors]
                if any(request.entity_name.lower() in name.lower() for name in investor_names):
                    backed.append({
                        "company": company.get("name"),
                        "industry": company.get("industry", ""),
                        "revenue": company.get("revenue", ""),
                        "funding_round": company.get("funding_round", ""),
                    })
            return {
                "investor": request.entity_name,
                "portfolio_companies": backed,
                "total": len(backed),
            }

        elif request.query_type == "industry":
            if not request.entity_name:
                raise HTTPException(status_code=400, detail="entity_name required for industry filter")
            all_companies = kg.get_all_companies()
            filtered = [
                c for c in all_companies
                if request.entity_name.lower() in c.get("industry", "").lower()
            ]
            return {"industry": request.entity_name, "companies": filtered, "total": len(filtered)}

        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown query_type: {request.query_type}. Valid: company, investor, all_companies, stats, industry"
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Graph query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/schema")
async def get_schema():
    """Return the knowledge graph schema."""
    return {
        "entities": ["Company", "Investor", "Industry", "Risk", "Person"],
        "relationships": [
            "INVESTED_IN (Investor → Company)",
            "OPERATES_IN (Company → Industry)",
            "HAS_RISK (Company → Risk)",
            "LED_BY (Company → Person)",
            "COMPETES_WITH (Company → Company)",
        ],
        "company_properties": [
            "entity_id", "name", "industry", "revenue", "growth_rate",
            "funding_round", "burn_rate", "runway_months", "nrr", "gross_margin", "tam"
        ]
    }
