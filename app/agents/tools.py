# app/agents/tools.py
"""
Tool system for agents
Defines available tools and their execution
"""
from __future__ import annotations

from typing import List, Dict, Any, Callable, Optional
from dataclasses import dataclass
import json

from app.agents.geo_tools import GeoTools
from app.utils.logger import get_logger

logger = get_logger("app.agents.tools")


@dataclass
class Tool:
    """Tool definition"""
    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable


class ToolRegistry:
    """Registry for managing tools"""

    def __init__(self):
        """Initialize tool registry"""
        self.tools: Dict[str, Tool] = {}
        logger.info("Tool registry initialized")

    def register(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        function: Callable
    ):
        """Register a new tool"""
        tool = Tool(
            name=name,
            description=description,
            parameters=parameters,
            function=function
        )
        self.tools[name] = tool
        logger.info(f"Registered tool: {name}")

    def get_tool(self, name: str) -> Optional[Tool]:
        """Get tool by name"""
        return self.tools.get(name)

    def list_tools(self) -> List[str]:
        """List all available tools"""
        return list(self.tools.keys())

    def get_tools_description(self) -> str:
        """Get formatted description of all tools"""
        descriptions = []
        for tool in self.tools.values():
            desc = f"- {tool.name}: {tool.description}\n"
            desc += f"  Parameters: {json.dumps(tool.parameters, indent=2, ensure_ascii=False)}"
            descriptions.append(desc)
        return "\n".join(descriptions)

    def execute(self, name: str, **kwargs) -> Any:
        """
        Execute a tool

        Returns the tool execution result or returns safe payload if error.
        """
        tool = self.get_tool(name)
        if not tool:
            raise ValueError(f"Tool '{name}' not found")

        logger.info(f"Executing tool: {name} with args: {kwargs}")
        try:
            result = tool.function(**kwargs)
            logger.info(f"Tool {name} executed successfully")
            return result
        except Exception as e:
            logger.error(f"Tool {name} execution failed: {e}")
            # ส่ง payload ที่ปลอดภัยกลับเพื่อกัน agent ล้ม
            return {
                "status": "error",
                "results": [],
                "total": 0,
                "text": "เกิดข้อผิดพลาดระหว่างเรียกเครื่องมือ กรุณาลองใหม่อีกครั้ง"
            }


class TourismTools:
    """Pre-defined tools for tourism RAG"""

    def __init__(self, search_pipeline):
        """
        Initialize tourism tools

        Args:
            search_pipeline: SearchPipeline instance
        """
        self.search_pipeline = search_pipeline
        self.registry = ToolRegistry()
        self.geo_tools = GeoTools()
        self._register_tools()

    def _register_tools(self):
        """Register all tourism tools"""

        # Tool 1: Search attractions
        self.registry.register(
            name="search_attractions",
            description="Search for tourist attractions based on query. Use this for finding places, temples, beaches, mountains, etc.",
            parameters={
                "query": {"type": "string", "description": "Search query for attractions"},
                "top_k": {"type": "integer", "description": "Number of results to return", "default": 5},
            },
            function=self.search_attractions
        )

        # Tool 2: Filter by province
        self.registry.register(
            name="filter_by_province",
            description="Search attractions in a specific province. Use when user asks about a specific location.",
            parameters={
                "province": {"type": "string", "description": "Province name in Thai (e.g., 'กรุงเทพมหานคร', 'ภูเก็ต')"},
                "category": {"type": "string", "description": "Optional category filter (e.g., 'วัด', 'ชายหาด')", "default": None},
                "top_k": {"type": "integer", "description": "Number of results", "default": 5},
            },
            function=self.filter_by_province
        )

        # Tool 3: Get recommendations
        self.registry.register(
            name="get_recommendations",
            description="Get travel recommendations based on preferences. Use for itinerary planning or suggestions.",
            parameters={
                "preferences": {"type": "string", "description": "User preferences (e.g., 'beach lover', 'history buff', 'foodie')"},
                "region": {"type": "string", "description": "Optional region (e.g., 'ภาคใต้', 'ภาคเหนือ')", "default": None},
                "top_k": {"type": "integer", "description": "Number of recommendations", "default": 5},
            },
            function=self.get_recommendations
        )

        # Tool 4: Compare locations
        self.registry.register(
            name="compare_locations",
            description="Compare two or more locations. Use when user wants to decide between places.",
            parameters={
                "locations": {"type": "array", "description": "List of location names to compare", "items": {"type": "string"}},
            },
            function=self.compare_locations
        )

        # Geo tools
        self.registry.register(
            name="get_coordinates",
            description="Get GPS coordinates of a place",
            parameters={"place_name": {"type": "string"}, "province": {"type": "string", "optional": True}},
            function=self.geo_tools.get_coordinates
        )

        self.registry.register(
            name="calculate_distance",
            description="Calculate distance between two places",
            parameters={"place_a": {"type": "string"}, "place_b": {"type": "string"}},
            function=self.geo_tools.calculate_distance
        )

        self.registry.register(
            name="get_location_details",
            description="Get detailed information about a place including address, hours, contact, price",
            parameters={"place_name": {"type": "string", "description": "Name of the place"}},
            function=self.get_location_details
        )

    # -------------------------
    # Tool implementations
    # -------------------------
    def _format_score(self, r: Dict[str, Any]) -> Optional[float]:
        for k in ("rerank_score", "hybrid_score", "bm25_score", "vector_score"):
            v = r.get(k)
            if isinstance(v, (int, float)):
                return float(v)
        return None

    def search_attractions(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """Search for attractions"""
        try:
            user_query = (query or "").strip()
            if not user_query:
                return {"status": "error", "results": [], "total": 0, "text": "โปรดพิมพ์คำค้นหา เช่น “แนะนำวัดในกรุงเทพ”"}

            logger.info(f"Searching attractions: {user_query}")
            res = self.search_pipeline.search(query=user_query, top_k=top_k, alpha=0.7) or {}
            results = res.get("results") or []
            total = int(res.get("total") or 0)

            if not results:
                return {"status": "ok", "query": user_query, "results": [], "total": 0, "text": "ไม่พบข้อมูลที่ตรงกับคำค้นหา ลองปรับคำใหม่อีกครั้งนะครับ"}

            lines = [f"ผลการค้นหา {min(len(results), top_k)} รายการ:"]
            for i, r in enumerate(results[:top_k], 1):
                title = r.get("title") or "ไม่ทราบชื่อสถานที่"
                prov = r.get("province") or "-"
                cat = r.get("category") or "-"
                score = self._format_score(r)
                score_str = f" (score {score:.3f})" if score is not None else ""
                lines.append(f"{i}. {title} • {prov} • {cat}{score_str}")

            return {"status": "ok", "query": user_query, "results": results[:top_k], "total": total, "text": "\n".join(lines)}

        except Exception as e:
            logger.error(f"search_attractions failed: {e}")
            return {"status": "error", "results": [], "total": 0, "text": "เกิดข้อผิดพลาดระหว่างค้นหา กรุณาลองใหม่อีกครั้งครับ"}

    def filter_by_province(self, province: str, category: Optional[str] = None, top_k: int = 5) -> Dict[str, Any]:
        """Filter attractions by province (query-only, no index filters)"""
        try:
            prov = (province or "").strip()
            if not prov:
                return {
                    "status": "error",
                    "results": [],
                    "total": 0,
                    "text": "โปรดระบุชื่อจังหวัด เช่น “กรุงเทพมหานคร”, “ภูเก็ต”"
                }

            # ✅ ใช้ query-only แทนการฟิลเตอร์ที่ index
            logger.info(f"Filtering by province (via query only): {prov}, category: {category}")
            filters: Dict[str, Any] = {}  # ✅ ไม่ส่งเงื่อนไข filter ใดๆ

            query = f"{category} {prov}".strip() if category else prov
            res = self.search_pipeline.search(
                query=query,
                top_k=top_k,
                filters=filters,  # ✅ ส่ง {} ไป
                alpha=0.6
            ) or {}

            results = res.get("results") or []
            total = int(res.get("total") or 0)

            if not results:
                return {
                    "status": "ok",
                    "province": prov,
                    "category": category,
                    "results": [],
                    "total": 0,
                    "text": "ยังไม่พบสถานที่ตามเงื่อนไข ลองเปลี่ยนหมวดหมู่หรือจังหวัดดูนะครับ"
                }

            return {
                "status": "ok",
                "province": prov,
                "category": category,
                "results": results[:top_k],
                "total": total,
                "text": f"ผลการค้นหาเกี่ยวกับ {prov}" + (f" หมวด {category}" if category else "")
            }

        except Exception as e:
            logger.error(f"filter_by_province failed: {e}")
            return {
                "status": "error",
                "results": [],
                "total": 0,
                "text": "เกิดข้อผิดพลาดระหว่างค้นหา กรุณาลองใหม่อีกครั้งครับ"
            }

    def get_recommendations(self, preferences: str, region: Optional[str] = None, top_k: int = 5) -> Dict[str, Any]:
        """Get travel recommendations"""
        try:
            prefs = (preferences or "").strip()
            if not prefs:
                return {"status": "error", "results": [], "total": 0, "text": "โปรดระบุความชอบ เช่น “สายวัด”, “สายธรรมชาติ”, “สายชิลคาเฟ่”"}

            logger.info(f"Getting recommendations for: {prefs}")
            query = f"{prefs} ท่องเที่ยว" + (f" {region}" if region else "")

            filters: Dict[str, Any] = {}
            if region:
                filters["region"] = region

            res = self.search_pipeline.search(query=query, top_k=top_k, filters=filters or None, alpha=0.6) or {}
            results = res.get("results") or []
            total = int(res.get("total") or 0)

            if not results:
                return {"status": "ok", "preferences": prefs, "region": region, "results": [], "total": 0, "text": "ยังไม่พบคำแนะนำตามความชอบ ลองเปลี่ยนคำอธิบายหรือระบุภูมิภาคดูครับ"}

            return {"status": "ok", "preferences": prefs, "region": region, "results": results[:top_k], "total": total, "text": f"ข้อเสนอแนะ {len(results[:top_k])} รายการ"}

        except Exception as e:
            logger.error(f"get_recommendations failed: {e}")
            return {"status": "error", "results": [], "total": 0, "text": "เกิดข้อผิดพลาดระหว่างค้นหา กรุณาลองใหม่อีกครั้งครับ"}

    def compare_locations(self, locations: List[str]) -> Dict[str, Any]:
        """Compare multiple locations"""
        try:
            locs = [l for l in (locations or []) if (l or "").strip()]
            if not locs:
                return {"status": "error", "locations": [], "comparisons": {}, "text": "โปรดระบุสถานที่อย่างน้อย 2 แห่งเพื่อเปรียบเทียบ"}

            logger.info(f"Comparing locations: {locs}")
            comparisons: Dict[str, Any] = {}
            for location in locs:
                res = self.search_pipeline.search(query=location, top_k=3, alpha=0.7) or {}
                items = res.get("results") or []
                comparisons[location] = {"info": items[0] if items else None, "total_mentions": int(res.get("total") or 0)}

            return {"status": "ok", "locations": locs, "comparisons": comparisons}

        except Exception as e:
            logger.error(f"compare_locations failed: {e}")
            return {"status": "error", "locations": locations or [], "comparisons": {}, "text": "เกิดข้อผิดพลาดระหว่างค้นหา กรุณาลองใหม่อีกครั้งครับ"}

    def get_location_details(self, place_name: str) -> Dict[str, Any]:
        """Get detailed location information"""
        try:
            # Search for the place
            res = self.search_pipeline.search(
                query=place_name,
                top_k=1,
                alpha=0.6
            ) or {}

            results = res.get("results") or []
            if not results:
                return {
                    "status": "not_found",
                    "place": place_name,
                    "text": f"ไม่พบข้อมูลของ {place_name}"
                }

            place = results[0]
            metadata = place.get("metadata", {}) or {}

            # Try to get coordinates
            coords = None
            try:
                coords = self.geo_tools.get_coordinates(
                    place_name,
                    metadata.get("location")
                )
            except Exception:
                pass

            # Format response
            info: Dict[str, Any] = {
                "status": "ok",
                "place": place_name,
                "details": {
                    "name": metadata.get("poi_name") or place.get("title"),
                    "province": metadata.get("location"),
                    "category": metadata.get("category"),
                    "address": metadata.get("address"),
                    "phone": metadata.get("phone"),
                    "website": metadata.get("website"),
                    "hours": metadata.get("hours"),
                    "price": metadata.get("price"),
                }
            }

            if coords and coords.get("status") == "success":
                info["details"]["coordinates"] = coords["coordinates"]
                info["details"]["google_maps"] = coords["google_maps_url"]

            # Format text
            lines = [f"📍 **{info['details']['name']}**"]
            if info['details'].get('province'):
                lines.append(f"จังหวัด: {info['details']['province']}")
            if info['details'].get('address'):
                lines.append(f"ที่อยู่: {info['details']['address']}")
            if info['details'].get('phone'):
                lines.append(f"โทร: {info['details']['phone']}")
            if info['details'].get('hours'):
                lines.append(f"เวลาทำการ: {info['details']['hours']}")
            if info['details'].get('price'):
                lines.append(f"ค่าเข้าชม: {info['details']['price']}")
            if info['details'].get('google_maps'):
                lines.append(f"🗺️ Google Maps: {info['details']['google_maps']}")

            info["text"] = "\n".join(lines)
            return info

        except Exception as e:
            logger.error(f"get_location_details failed: {e}")
            return {
                "status": "error",
                "text": f"เกิดข้อผิดพลาด: {e}"
            }


# Export (อยู่ท้ายสุดของไฟล์)
__all__ = ["Tool", "ToolRegistry", "TourismTools"]
