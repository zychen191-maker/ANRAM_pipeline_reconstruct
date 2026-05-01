"""
Module for mapping crashes to iRAP locations based on proximity (50 meters).
"""

import pandas as pd
import numpy as np


class CrashProximityMapper:
    """
    Maps crashes to iRAP data sections based on geographic proximity.
    Uses the Haversine formula with vectorized numpy operations for efficiency.
    """
    
    # Earth's radius in meters
    EARTH_RADIUS_M = 6371000
    PROXIMITY_THRESHOLD_M = 50
    
    def __init__(self, crash_df, irap_df, crash_lat_col, crash_lon_col, 
                 irap_lat_col, irap_lon_col, crash_type_col='Crash_Type', verbose=True):
        """
        Initialize the mapper with crash and iRAP data.
        
        Parameters:
        -----------
        crash_df : pd.DataFrame
            DataFrame containing crash data with latitude/longitude
        irap_df : pd.DataFrame
            DataFrame containing iRAP section data with latitude/longitude
        crash_lat_col : str
            Name of latitude column in crash_df
        crash_lon_col : str
            Name of longitude column in crash_df
        irap_lat_col : str
            Name of latitude column in irap_df
        irap_lon_col : str
            Name of longitude column in irap_df
        crash_type_col : str
            Name of crash type column in crash_df
        verbose : bool
            Whether to print progress updates during mapping.
        """
        self.crash_df = crash_df.copy()
        self.irap_df = irap_df.copy()
        self.crash_lat_col = crash_lat_col
        self.crash_lon_col = crash_lon_col
        self.irap_lat_col = irap_lat_col
        self.irap_lon_col = irap_lon_col
        self.crash_type_col = crash_type_col
        self.verbose = verbose
    
    @staticmethod
    def haversine_distance_vectorized(lat1, lon1, lat2_arr, lon2_arr):
        """
        Calculate the great circle distance between one point and multiple points
        using vectorized numpy operations (much faster than loop).
        
        lat1, lon1: single point coordinates (in decimal degrees)
        lat2_arr, lon2_arr: arrays of coordinates (in decimal degrees)
        
        Returns distances in meters as numpy array.
        """
        # Convert to radians
        lat1_rad = np.radians(lat1)
        lon1_rad = np.radians(lon1)
        lat2_rad = np.radians(lat2_arr)
        lon2_rad = np.radians(lon2_arr)
        
        # Haversine formula
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        distance = CrashProximityMapper.EARTH_RADIUS_M * c
        
        return distance
    
    def map_crashes_to_irap(self):
        """
        Map crashes to iRAP sections based on proximity using vectorized operations.
        Creates new columns in irap_df for each crash type with counts.
        
        Returns the modified irap_df with crash count columns.
        """
        # Get unique crash types
        crash_types = sorted(self.crash_df[self.crash_type_col].unique())
        
        # Initialize columns for each crash type with 0
        for crash_type in crash_types:
            self.irap_df[crash_type] = 0
        
        # Get crash coordinates as numpy arrays (faster than repeated DataFrame access)
        crash_lats = self.crash_df[self.crash_lat_col].values
        crash_lons = self.crash_df[self.crash_lon_col].values
        crash_types_arr = self.crash_df[self.crash_type_col].values
        
        if self.verbose:
            print(f"Processing {len(self.irap_df)} iRAP sections against {len(self.crash_df)} crashes...")
        
        report_every = max(1, len(self.irap_df) // 20)
        
        # For each iRAP row, find nearby crashes and count by type
        for idx, row in self.irap_df.iterrows():
            if self.verbose and ((idx + 1) % report_every == 0 or idx == len(self.irap_df) - 1):
                pct = (idx + 1) / len(self.irap_df) * 100
                print(f"  Progress: {idx + 1}/{len(self.irap_df)} ({pct:.1f}%)")
            
            irap_lat = row[self.irap_lat_col]
            irap_lon = row[self.irap_lon_col]
            
            # Vectorized distance calculation
            distances = self.haversine_distance_vectorized(
                irap_lat, irap_lon,
                crash_lats, crash_lons
            )
            
            # Find crashes within threshold
            nearby_mask = distances <= self.PROXIMITY_THRESHOLD_M
            nearby_types = crash_types_arr[nearby_mask]
            
            # Count by crash type
            unique_types, counts = np.unique(nearby_types, return_counts=True)
            
            # Add counts to the irap_df row
            for crash_type, count in zip(unique_types, counts):
                self.irap_df.at[idx, crash_type] = count
        
        print("Done!")
        return self.irap_df


def map_crashes_by_proximity(crash_df, irap_df, proximity_threshold_m=50, verbose=True):
    """
    Convenience function to map crashes to iRAP data by proximity.
    
    Parameters:
    -----------
    crash_df : pd.DataFrame
        DataFrame with crashes and ' LATITUDE GDA94', ' LONGITUDE GDA94' columns
    irap_df : pd.DataFrame
        DataFrame with iRAP sections and 'Latitude', 'Longitude' columns
    proximity_threshold_m : int
        Proximity threshold in meters (default: 50)
    verbose : bool
        Whether to print progress updates while mapping.
    
    Returns:
    --------
    pd.DataFrame
        Modified irap_df with crash type count columns
    """
    mapper = CrashProximityMapper(
        crash_df=crash_df,
        irap_df=irap_df,
        crash_lat_col='CRASH_LATITUDE_GDA94',
        crash_lon_col='CRASH_LONGITUDE_GDA94',
        irap_lat_col='Latitude',
        irap_lon_col='Longitude',
        crash_type_col='Crash_Type',
        verbose=verbose
    )
    
    # Set the proximity threshold if different from default
    if proximity_threshold_m != 50:
        CrashProximityMapper.PROXIMITY_THRESHOLD_M = proximity_threshold_m
    
    return mapper.map_crashes_to_irap()
