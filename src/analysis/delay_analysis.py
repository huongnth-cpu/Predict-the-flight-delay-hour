"""
Flight Delay Analysis Module
Comprehensive statistical analysis of flight delay patterns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Dict, List, Tuple, Any
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)

class FlightDelayAnalyzer:
    """Comprehensive flight delay analyzer"""
    
    def __init__(self):
        self.analysis_results = {}
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load flight data"""
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def basic_statistics(self, df: pd.DataFrame) -> Dict:
        """Calculate basic statistics for delay analysis"""
        logger.info("Calculating basic statistics")
        
        stats_dict = {
            'total_flights': len(df),
            'delayed_flights': len(df[df['arr_delay'] > 0]),
            'on_time_flights': len(df[df['arr_delay'] <= 0]),
            'significantly_delayed': len(df[df['arr_delay'] >= 15]),
            'delay_rate': (len(df[df['arr_delay'] > 0]) / len(df)) * 100,
            'significant_delay_rate': (len(df[df['arr_delay'] >= 15]) / len(df)) * 100,
            'mean_delay': df['arr_delay'].mean(),
            'median_delay': df['arr_delay'].median(),
            'std_delay': df['arr_delay'].std(),
            'min_delay': df['arr_delay'].min(),
            'max_delay': df['arr_delay'].max()
        }
        
        return stats_dict
    
    def analyze_by_carrier(self, df: pd.DataFrame) -> Dict:
        """Analyze delay patterns by carrier"""
        logger.info("Analyzing delays by carrier")
        
        carrier_analysis = df.groupby('carrier').agg({
            'arr_delay': ['count', 'mean', 'median', 'std', 'min', 'max'],
            'dep_delay': ['mean', 'median', 'std']
        }).round(2)
        
        # Calculate delay rates
        carrier_delay_rates = df.groupby('carrier').apply(
            lambda x: (x['arr_delay'] > 0).sum() / len(x) * 100
        ).round(2)
        
        carrier_significant_delay_rates = df.groupby('carrier').apply(
            lambda x: (x['arr_delay'] >= 15).sum() / len(x) * 100
        ).round(2)
        
        analysis = {
            'statistics': carrier_analysis.to_dict(),
            'delay_rates': carrier_delay_rates.to_dict(),
            'significant_delay_rates': carrier_significant_delay_rates.to_dict(),
            'best_carrier': carrier_delay_rates.idxmin(),
            'worst_carrier': carrier_delay_rates.idxmax()
        }
        
        return analysis
    
    def analyze_by_airport(self, df: pd.DataFrame) -> Dict:
        """Analyze delay patterns by airport"""
        logger.info("Analyzing delays by airport")
        
        # Origin airport analysis
        origin_analysis = df.groupby('origin').agg({
            'arr_delay': ['count', 'mean', 'median', 'std'],
            'dep_delay': ['mean', 'median', 'std']
        }).round(2)
        
        # Destination airport analysis
        dest_analysis = df.groupby('dest').agg({
            'arr_delay': ['count', 'mean', 'median', 'std'],
            'dep_delay': ['mean', 'median', 'std']
        }).round(2)
        
        # Delay rates by origin
        origin_delay_rates = df.groupby('origin').apply(
            lambda x: (x['arr_delay'] > 0).sum() / len(x) * 100
        ).round(2)
        
        # Delay rates by destination
        dest_delay_rates = df.groupby('dest').apply(
            lambda x: (x['arr_delay'] > 0).sum() / len(x) * 100
        ).round(2)
        
        analysis = {
            'origin_statistics': origin_analysis.to_dict(),
            'destination_statistics': dest_analysis.to_dict(),
            'origin_delay_rates': origin_delay_rates.to_dict(),
            'destination_delay_rates': dest_delay_rates.to_dict(),
            'most_delayed_origin': origin_delay_rates.idxmax(),
            'least_delayed_origin': origin_delay_rates.idxmin(),
            'most_delayed_destination': dest_delay_rates.idxmax(),
            'least_delayed_destination': dest_delay_rates.idxmin()
        }
        
        return analysis
    
    def analyze_by_time(self, df: pd.DataFrame) -> Dict:
        """Analyze delay patterns by time factors"""
        logger.info("Analyzing delays by time factors")
        
        # By hour
        hour_analysis = df.groupby('hour').agg({
            'arr_delay': ['count', 'mean', 'median', 'std']
        }).round(2)
        
        hour_delay_rates = df.groupby('hour').apply(
            lambda x: (x['arr_delay'] > 0).sum() / len(x) * 100
        ).round(2)
        
        # By month
        month_analysis = df.groupby('month').agg({
            'arr_delay': ['count', 'mean', 'median', 'std']
        }).round(2)
        
        month_delay_rates = df.groupby('month').apply(
            lambda x: (x['arr_delay'] > 0).sum() / len(x) * 100
        ).round(2)
        
        # By day of month
        day_analysis = df.groupby('day').agg({
            'arr_delay': ['count', 'mean', 'median', 'std']
        }).round(2)
        
        day_delay_rates = df.groupby('day').apply(
            lambda x: (x['arr_delay'] > 0).sum() / len(x) * 100
        ).round(2)
        
        analysis = {
            'hour_statistics': hour_analysis.to_dict(),
            'hour_delay_rates': hour_delay_rates.to_dict(),
            'month_statistics': month_analysis.to_dict(),
            'month_delay_rates': month_delay_rates.to_dict(),
            'day_statistics': day_analysis.to_dict(),
            'day_delay_rates': day_delay_rates.to_dict(),
            'peak_delay_hour': hour_delay_rates.idxmax(),
            'lowest_delay_hour': hour_delay_rates.idxmin(),
            'peak_delay_month': month_delay_rates.idxmax(),
            'lowest_delay_month': month_delay_rates.idxmin()
        }
        
        return analysis
    
    def analyze_by_route(self, df: pd.DataFrame) -> Dict:
        """Analyze delay patterns by route"""
        logger.info("Analyzing delays by route")
        
        # Create route column
        df['route'] = df['origin'] + '-' + df['dest']
        
        # Route analysis
        route_analysis = df.groupby('route').agg({
            'arr_delay': ['count', 'mean', 'median', 'std'],
            'distance': ['mean', 'min', 'max']
        }).round(2)
        
        # Delay rates by route
        route_delay_rates = df.groupby('route').apply(
            lambda x: (x['arr_delay'] > 0).sum() / len(x) * 100
        ).round(2)
        
        # Filter routes with sufficient data
        route_counts = df['route'].value_counts()
        significant_routes = route_counts[route_counts >= 10].index
        
        significant_route_analysis = route_analysis.loc[significant_routes]
        significant_route_delay_rates = route_delay_rates[significant_routes]
        
        analysis = {
            'route_statistics': significant_route_analysis.to_dict(),
            'route_delay_rates': significant_route_delay_rates.to_dict(),
            'most_delayed_route': significant_route_delay_rates.idxmax(),
            'least_delayed_route': significant_route_delay_rates.idxmin(),
            'total_routes': len(df['route'].unique()),
            'significant_routes': len(significant_routes)
        }
        
        return analysis
    
    def analyze_by_distance(self, df: pd.DataFrame) -> Dict:
        """Analyze delay patterns by distance"""
        logger.info("Analyzing delays by distance")
        
        # Create distance categories
        df['distance_category'] = pd.cut(
            df['distance'], 
            bins=[0, 500, 1000, 2000, 5000], 
            labels=['Short (0-500)', 'Medium (500-1000)', 'Long (1000-2000)', 'Very Long (2000+)']
        )
        
        # Distance analysis
        distance_analysis = df.groupby('distance_category').agg({
            'arr_delay': ['count', 'mean', 'median', 'std'],
            'distance': ['mean', 'min', 'max']
        }).round(2)
        
        # Delay rates by distance
        distance_delay_rates = df.groupby('distance_category').apply(
            lambda x: (x['arr_delay'] > 0).sum() / len(x) * 100
        ).round(2)
        
        # Correlation analysis
        correlation = df['distance'].corr(df['arr_delay'])
        
        analysis = {
            'distance_statistics': distance_analysis.to_dict(),
            'distance_delay_rates': distance_delay_rates.to_dict(),
            'distance_delay_correlation': correlation,
            'most_delayed_distance_category': distance_delay_rates.idxmax(),
            'least_delayed_distance_category': distance_delay_rates.idxmin()
        }
        
        return analysis
    
    def correlation_analysis(self, df: pd.DataFrame) -> Dict:
        """Perform correlation analysis between variables"""
        logger.info("Performing correlation analysis")
        
        # Select numerical columns
        numerical_cols = ['hour', 'month', 'day', 'distance', 'dep_delay', 'arr_delay']
        correlation_matrix = df[numerical_cols].corr()
        
        # Find strong correlations with arrival delay
        arr_delay_correlations = correlation_matrix['arr_delay'].abs().sort_values(ascending=False)
        
        analysis = {
            'correlation_matrix': correlation_matrix.to_dict(),
            'arr_delay_correlations': arr_delay_correlations.to_dict(),
            'strongest_correlation': arr_delay_correlations.index[1],  # Skip arr_delay itself
            'correlation_strength': arr_delay_correlations.iloc[1]
        }
        
        return analysis
    
    def comprehensive_analysis(self, df: pd.DataFrame) -> Dict:
        """Perform comprehensive delay analysis"""
        logger.info("Performing comprehensive delay analysis")
        
        analysis_results = {
            'basic_statistics': self.basic_statistics(df),
            'carrier_analysis': self.analyze_by_carrier(df),
            'airport_analysis': self.analyze_by_airport(df),
            'time_analysis': self.analyze_by_time(df),
            'route_analysis': self.analyze_by_route(df),
            'distance_analysis': self.analyze_by_distance(df),
            'correlation_analysis': self.correlation_analysis(df)
        }
        
        self.analysis_results = analysis_results
        return analysis_results
    
    def save_analysis_results(self, output_path: str = 'outputs/reports/delay_analysis_results.json'):
        """Save analysis results to JSON file"""
        logger.info(f"Saving analysis results to {output_path}")
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.analysis_results, f, indent=2, default=str)
        
        logger.info("Analysis results saved successfully")
    
    def generate_summary_report(self) -> str:
        """Generate a summary report of the analysis"""
        if not self.analysis_results:
            return "No analysis results available. Please run comprehensive_analysis first."
        
        basic_stats = self.analysis_results['basic_statistics']
        carrier_analysis = self.analysis_results['carrier_analysis']
        time_analysis = self.analysis_results['time_analysis']
        
        report = f"""
# FLIGHT DELAY ANALYSIS SUMMARY

## Overall Statistics
- **Total Flights**: {basic_stats['total_flights']:,}
- **Delay Rate**: {basic_stats['delay_rate']:.1f}%
- **Significant Delay Rate (≥15 min)**: {basic_stats['significant_delay_rate']:.1f}%
- **Average Delay**: {basic_stats['mean_delay']:.1f} minutes
- **Median Delay**: {basic_stats['median_delay']:.1f} minutes

## Carrier Performance
- **Best Carrier**: {carrier_analysis['best_carrier']} ({carrier_analysis['delay_rates'][carrier_analysis['best_carrier']]:.1f}% delay rate)
- **Worst Carrier**: {carrier_analysis['worst_carrier']} ({carrier_analysis['delay_rates'][carrier_analysis['worst_carrier']]:.1f}% delay rate)

## Time Patterns
- **Peak Delay Hour**: {time_analysis['peak_delay_hour']}:00 ({time_analysis['hour_delay_rates'][time_analysis['peak_delay_hour']]:.1f}% delay rate)
- **Lowest Delay Hour**: {time_analysis['lowest_delay_hour']}:00 ({time_analysis['hour_delay_rates'][time_analysis['lowest_delay_hour']]:.1f}% delay rate)
- **Peak Delay Month**: Month {time_analysis['peak_delay_month']} ({time_analysis['month_delay_rates'][time_analysis['peak_delay_month']]:.1f}% delay rate)

## Key Insights
1. {basic_stats['delay_rate']:.1f}% of flights experience delays
2. {basic_stats['significant_delay_rate']:.1f}% of flights have significant delays (≥15 minutes)
3. The average delay is {basic_stats['mean_delay']:.1f} minutes
4. Hour {time_analysis['peak_delay_hour']} has the highest delay rate
5. {carrier_analysis['best_carrier']} has the best on-time performance
        """
        
        return report

def main():
    """Main function for delay analysis"""
    analyzer = FlightDelayAnalyzer()
    
    try:
        # Load data
        df = analyzer.load_data('nycflights.csv')
        
        # Perform comprehensive analysis
        results = analyzer.comprehensive_analysis(df)
        
        # Save results
        analyzer.save_analysis_results()
        
        # Generate and print summary
        summary = analyzer.generate_summary_report()
        print(summary)
        
        # Save summary to file
        with open('outputs/reports/delay_analysis_summary.md', 'w') as f:
            f.write(summary)
        
        print("\nAnalysis completed successfully!")
        print("Results saved to outputs/reports/")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise

if __name__ == "__main__":
    main()
