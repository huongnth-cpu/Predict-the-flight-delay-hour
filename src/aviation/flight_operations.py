"""
Flight Operations Management Module
Professional aviation industry components
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class FlightInfo:
    """Flight information data class"""
    flight_id: str
    carrier: str
    origin: str
    destination: str
    scheduled_departure: datetime
    scheduled_arrival: datetime
    actual_departure: Optional[datetime] = None
    actual_arrival: Optional[datetime] = None
    aircraft_type: str = "Unknown"
    distance: float = 0.0
    delay_threshold: int = 15

class AviationDataProcessor:
    """Professional aviation data processor"""
    
    def __init__(self):
        self.airport_codes = {
            'JFK': 'John F. Kennedy International Airport',
            'LGA': 'LaGuardia Airport', 
            'EWR': 'Newark Liberty International Airport',
            'LAX': 'Los Angeles International Airport',
            'SFO': 'San Francisco International Airport',
            'ORD': 'O\'Hare International Airport',
            'DFW': 'Dallas/Fort Worth International Airport',
            'ATL': 'Hartsfield-Jackson Atlanta International Airport',
            'DEN': 'Denver International Airport',
            'LAS': 'McCarran International Airport',
            'PHX': 'Phoenix Sky Harbor International Airport',
            'SEA': 'Seattle-Tacoma International Airport',
            'MIA': 'Miami International Airport',
            'MSP': 'Minneapolis-Saint Paul International Airport',
            'MDW': 'Chicago Midway International Airport',
            'STL': 'St. Louis Lambert International Airport'
        }
        
        self.carrier_names = {
            'AA': 'American Airlines',
            'UA': 'United Airlines',
            'DL': 'Delta Air Lines',
            'WN': 'Southwest Airlines',
            'B6': 'JetBlue Airways',
            'EV': 'ExpressJet Airlines',
            'F9': 'Frontier Airlines',
            'FL': 'AirTran Airways',
            'MQ': 'Envoy Air',
            'US': 'US Airways',
            'VX': 'Virgin America',
            'YV': 'Mesa Airlines'
        }
        
        self.aircraft_types = {
            'AA': ['B737', 'B777', 'A320', 'B787'],
            'UA': ['B737', 'B777', 'A320', 'B787'],
            'DL': ['B737', 'B777', 'A320', 'B787'],
            'WN': ['B737', 'B737MAX'],
            'B6': ['A320', 'A321', 'E190'],
            'EV': ['CRJ200', 'CRJ700', 'ERJ145'],
            'F9': ['A320', 'A321'],
            'FL': ['B717', 'B737'],
            'MQ': ['CRJ200', 'CRJ700', 'ERJ145'],
            'US': ['A320', 'A321', 'B737'],
            'VX': ['A320', 'A321'],
            'YV': ['CRJ200', 'CRJ700', 'ERJ145']
        }
    
    def get_airport_info(self, code: str) -> Dict[str, str]:
        """Get airport information by code"""
        return {
            'code': code,
            'name': self.airport_codes.get(code, 'Unknown Airport'),
            'city': self._get_airport_city(code)
        }
    
    def get_carrier_info(self, code: str) -> Dict[str, str]:
        """Get carrier information by code"""
        return {
            'code': code,
            'name': self.carrier_names.get(code, 'Unknown Carrier'),
            'aircraft_types': self.aircraft_types.get(code, [])
        }
    
    def _get_airport_city(self, code: str) -> str:
        """Get city name for airport code"""
        city_mapping = {
            'JFK': 'New York',
            'LGA': 'New York',
            'EWR': 'Newark',
            'LAX': 'Los Angeles',
            'SFO': 'San Francisco',
            'ORD': 'Chicago',
            'DFW': 'Dallas',
            'ATL': 'Atlanta',
            'DEN': 'Denver',
            'LAS': 'Las Vegas',
            'PHX': 'Phoenix',
            'SEA': 'Seattle',
            'MIA': 'Miami',
            'MSP': 'Minneapolis',
            'MDW': 'Chicago',
            'STL': 'St. Louis'
        }
        return city_mapping.get(code, 'Unknown')
    
    def calculate_flight_duration(self, distance: float, aircraft_type: str = "B737") -> float:
        """Calculate estimated flight duration based on distance and aircraft type"""
        # Average speeds by aircraft type (mph)
        aircraft_speeds = {
            'B737': 500,
            'B777': 550,
            'A320': 500,
            'B787': 560,
            'B737MAX': 500,
            'A321': 500,
            'E190': 450,
            'CRJ200': 400,
            'CRJ700': 420,
            'ERJ145': 380,
            'B717': 450,
            'A320': 500
        }
        
        speed = aircraft_speeds.get(aircraft_type, 500)
        duration_hours = distance / speed
        return duration_hours
    
    def get_delay_category(self, delay_minutes: int) -> str:
        """Categorize delay severity"""
        if delay_minutes < 0:
            return "Early"
        elif delay_minutes == 0:
            return "On Time"
        elif delay_minutes <= 15:
            return "Minor Delay"
        elif delay_minutes <= 60:
            return "Moderate Delay"
        elif delay_minutes <= 180:
            return "Significant Delay"
        else:
            return "Major Delay"
    
    def get_delay_reason_code(self, delay_minutes: int, weather_factor: float = 0.0) -> str:
        """Get delay reason code based on delay severity and weather"""
        if delay_minutes <= 0:
            return "ONTIME"
        elif delay_minutes <= 15:
            return "MINOR"
        elif delay_minutes <= 60:
            if weather_factor > 0.5:
                return "WEATHER"
            else:
                return "AIRLINE"
        elif delay_minutes <= 180:
            if weather_factor > 0.3:
                return "WEATHER"
            else:
                return "AIRLINE"
        else:
            return "MAJOR"

class FlightDelayAnalyzer:
    """Professional flight delay analyzer"""
    
    def __init__(self):
        self.processor = AviationDataProcessor()
    
    def analyze_delay_patterns(self, df: pd.DataFrame) -> Dict:
        """Analyze delay patterns by various factors"""
        analysis = {}
        
        # Delay by hour
        df['hour'] = pd.to_datetime(df.get('scheduled_departure', df.get('hour', 0))).dt.hour
        delay_by_hour = df.groupby('hour')['arr_delay'].agg(['mean', 'std', 'count']).round(2)
        analysis['delay_by_hour'] = delay_by_hour.to_dict()
        
        # Delay by carrier
        delay_by_carrier = df.groupby('carrier')['arr_delay'].agg(['mean', 'std', 'count']).round(2)
        analysis['delay_by_carrier'] = delay_by_carrier.to_dict()
        
        # Delay by route
        df['route'] = df['origin'] + '-' + df['dest']
        delay_by_route = df.groupby('route')['arr_delay'].agg(['mean', 'std', 'count']).round(2)
        analysis['delay_by_route'] = delay_by_route.to_dict()
        
        # Delay by distance
        df['distance_category'] = pd.cut(df['distance'], 
                                       bins=[0, 500, 1000, 2000, 5000], 
                                       labels=['Short', 'Medium', 'Long', 'Very Long'])
        delay_by_distance = df.groupby('distance_category')['arr_delay'].agg(['mean', 'std', 'count']).round(2)
        analysis['delay_by_distance'] = delay_by_distance.to_dict()
        
        return analysis
    
    def get_operational_metrics(self, df: pd.DataFrame) -> Dict:
        """Calculate operational metrics"""
        total_flights = len(df)
        on_time_flights = len(df[df['arr_delay'] <= 0])
        delayed_flights = len(df[df['arr_delay'] > 0])
        significantly_delayed = len(df[df['arr_delay'] > 15])
        
        metrics = {
            'total_flights': total_flights,
            'on_time_flights': on_time_flights,
            'delayed_flights': delayed_flights,
            'significantly_delayed': significantly_delayed,
            'on_time_percentage': (on_time_flights / total_flights) * 100,
            'delay_percentage': (delayed_flights / total_flights) * 100,
            'significant_delay_percentage': (significantly_delayed / total_flights) * 100,
            'average_delay': df['arr_delay'].mean(),
            'median_delay': df['arr_delay'].median(),
            'max_delay': df['arr_delay'].max()
        }
        
        return metrics
    
    def predict_operational_impact(self, delay_minutes: int, flight_count: int) -> Dict:
        """Predict operational impact of delays"""
        impact = {
            'passenger_impact': {
                'estimated_passengers_affected': flight_count * 150,  # Average passengers per flight
                'connection_misses': max(0, delay_minutes - 30) * flight_count * 0.1,
                'overnight_accommodations': max(0, delay_minutes - 120) * flight_count * 0.05
            },
            'cost_impact': {
                'fuel_costs': delay_minutes * flight_count * 50,  # $50 per minute per flight
                'crew_costs': delay_minutes * flight_count * 25,  # $25 per minute per flight
                'passenger_compensation': max(0, delay_minutes - 60) * flight_count * 200,
                'total_estimated_cost': 0
            }
        }
        
        # Calculate total cost
        total_cost = (impact['cost_impact']['fuel_costs'] + 
                     impact['cost_impact']['crew_costs'] + 
                     impact['cost_impact']['passenger_compensation'])
        impact['cost_impact']['total_estimated_cost'] = total_cost
        
        return impact
