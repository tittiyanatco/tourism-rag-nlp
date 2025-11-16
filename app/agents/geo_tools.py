"""
Geo-location tools for MCP
"""
import math
from typing import List, Dict
from app.utils.location_cache import LocationCache
from app.utils.logger import get_logger

logger = get_logger(__name__)


class GeoTools:
    """Geo-location tools"""
    
    def __init__(self):
        self.location_cache = LocationCache()
    
    def get_coordinates(self, place_name: str, province: str = None) -> Dict:
        """
        Get GPS coordinates of a place
        
        Args:
            place_name: Place name
            province: Province name (optional)
            
        Returns:
            Coordinates info
        """
        logger.info(f"📍 Getting coordinates: {place_name}")
        
        result = self.location_cache.get_coordinates(place_name, province)
        
        if result.get("found"):
            return {
                "status": "success",
                "place": place_name,
                "province": province,
                "coordinates": {
                    "latitude": result["lat"],
                    "longitude": result["lon"]
                },
                "google_maps_url": f"https://www.google.com/maps?q={result['lat']},{result['lon']}",
                "display_name": result.get("display_name", "")
            }
        
        return {
            "status": "not_found",
            "place": place_name,
            "message": "ไม่พบพิกัดของสถานที่นี้"
        }
    
    def calculate_distance(self, place_a: str, place_b: str) -> Dict:
        """
        Calculate distance between two places
        
        Args:
            place_a: First place
            place_b: Second place
            
        Returns:
            Distance info
        """
        logger.info(f"📏 Calculating distance: {place_a} → {place_b}")
        
        # Get coordinates
        coord_a = self.location_cache.get_coordinates(place_a)
        coord_b = self.location_cache.get_coordinates(place_b)
        
        if not coord_a.get("found") or not coord_b.get("found"):
            return {
                "status": "error",
                "message": "ไม่พบพิกัดของสถานที่อย่างน้อย 1 แห่ง"
            }
        
        # Haversine formula
        lat1, lon1 = coord_a["lat"], coord_a["lon"]
        lat2, lon2 = coord_b["lat"], coord_b["lon"]
        
        R = 6371  # Earth radius in km
        
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        delta_lat = math.radians(lat2 - lat1)
        delta_lon = math.radians(lon2 - lon1)
        
        a = (math.sin(delta_lat/2)**2 + 
             math.cos(lat1_rad) * math.cos(lat2_rad) * 
             math.sin(delta_lon/2)**2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        distance = R * c
        
        # Estimate travel time (60 km/h average)
        hours = distance / 60
        
        return {
            "status": "success",
            "from": place_a,
            "to": place_b,
            "distance_km": round(distance, 2),
            "estimated_travel_time": {
                "hours": int(hours),
                "minutes": int((hours % 1) * 60)
            },
            "google_maps_directions": f"https://www.google.com/maps/dir/{lat1},{lon1}/{lat2},{lon2}"
        }
    
    def get_nearby_places(
        self,
        place_name: str,
        all_places: List[Dict],
        radius_km: float = 10
    ) -> Dict:
        """
        Find places within radius
        
        Args:
            place_name: Reference place
            all_places: List of all places with coordinates
            radius_km: Search radius
            
        Returns:
            Nearby places
        """
        logger.info(f"🔍 Finding places near {place_name} within {radius_km}km")
        
        # Get reference coordinates
        ref_coord = self.location_cache.get_coordinates(place_name)
        
        if not ref_coord.get("found"):
            return {
                "status": "error",
                "message": f"ไม่พบสถานที่: {place_name}"
            }
        
        ref_lat, ref_lon = ref_coord["lat"], ref_coord["lon"]
        
        # Calculate distances
        nearby = []
        for place in all_places:
            if place.get("coordinates"):
                lat2 = place["coordinates"].get("lat")
                lon2 = place["coordinates"].get("lon")
                
                if lat2 and lon2:
                    # Haversine
                    R = 6371
                    lat1_rad = math.radians(ref_lat)
                    lat2_rad = math.radians(lat2)
                    delta_lat = math.radians(lat2 - ref_lat)
                    delta_lon = math.radians(lon2 - ref_lon)
                    
                    a = (math.sin(delta_lat/2)**2 + 
                         math.cos(lat1_rad) * math.cos(lat2_rad) * 
                         math.sin(delta_lon/2)**2)
                    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
                    distance = R * c
                    
                    if distance <= radius_km and distance > 0:
                        nearby.append({
                            "name": place.get("title", "Unknown"),
                            "distance_km": round(distance, 2),
                            "province": place.get("province"),
                            "category": place.get("category")
                        })
        
        # Sort by distance
        nearby.sort(key=lambda x: x["distance_km"])
        
        return {
            "status": "success",
            "reference": place_name,
            "radius_km": radius_km,
            "nearby_places": nearby,
            "total": len(nearby)
        }


# Export
__all__ = ['GeoTools']