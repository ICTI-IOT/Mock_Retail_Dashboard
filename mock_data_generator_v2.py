import pandas as pd
import numpy as np
import requests
from datetime import date

def get_holidays_2024():
    """Returns a dictionary of 2024 Philippine holidays and event multipliers."""
    # Based on Proclamation No. 368, s. 2023 and Proclamation No. 453, s. 2024
    holidays = {
        date(2024, 1, 1): 2.0,    # New Year's Day
        date(2024, 2, 9): 1.5,    # Additional Special Non-working Day (Chinese New Year Eve)
        date(2024, 2, 10): 1.8,   # Chinese New Year
        date(2024, 3, 28): 1.7,   # Maundy Thursday
        date(2024, 3, 29): 1.7,   # Good Friday
        date(2024, 3, 30): 1.5,   # Black Saturday
        date(2024, 4, 9): 1.4,    # Araw ng Kagitingan
        date(2024, 4, 10): 1.8,   # Eid'l Fitr
        date(2024, 5, 1): 1.4,    # Labor Day
        date(2024, 6, 12): 1.6,   # Independence Day
        date(2024, 6, 17): 1.8,   # Eid'l Adha
        date(2024, 8, 21): 1.3,   # Ninoy Aquino Day
        date(2024, 8, 26): 1.5,   # National Heroes Day
        date(2024, 11, 1): 1.7,   # All Saints' Day
        date(2024, 11, 2): 1.5,   # All Souls' Day
        date(2024, 11, 30): 1.4,  # Bonifacio Day
        date(2024, 12, 8): 1.5,   # Feast of the Immaculate Conception
        date(2024, 12, 24): 1.8,  # Christmas Eve
        date(2024, 12, 25): 2.2,  # Christmas Day
        date(2024, 12, 30): 1.6,  # Rizal Day
        date(2024, 12, 31): 1.9,  # Last Day of the Year
    }
    return holidays

def generate_mock_data(site_info, year):
    """
    Generates a mock dataset for a given site and year.

    Args:
        site_info (dict): A dictionary containing site information (name, lat, lng).
        year (int): The year for which to generate data.

    Returns:
        pandas.DataFrame: A DataFrame containing the mock dataset.
    """
    start_date = f'{year}-01-01'
    end_date = f'{year}-12-31'

    timestamps = pd.to_datetime(pd.date_range(start=start_date, end=end_date, freq='30T'))
    df = pd.DataFrame({'timestamp': timestamps})
    df['site'] = site_info['name']

    # --- Weather Data ---
    try:
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": site_info['lat'],
            "longitude": site_info['lng'],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "temperature_2m,relativehumidity_2m,weathercode"
        }
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        weather_data = response.json()

        weather_df = pd.DataFrame(weather_data['hourly'])
        weather_df['time'] = pd.to_datetime(weather_df['time'])
        weather_df = weather_df.set_index('time').resample('30T').ffill().reset_index()

        def map_weather(code):
            if code in [0, 1]: return 'Clear'
            if code == 2: return 'Partly Cloudy'
            if code == 3: return 'Cloudy'
            if code in [45, 48]: return 'Foggy'
            if code in [51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82]: return 'Rainy'
            if code in [71, 73, 75, 77, 85, 86]: return 'Snowy'
            if code in [95, 96, 99]: return 'Thunderstorm'
            return 'Clear'

        weather_df['weather'] = weather_df['weathercode'].apply(map_weather)
        df = pd.merge(df, weather_df[['time', 'temperature_2m', 'relativehumidity_2m', 'weather']], 
                      left_on='timestamp', right_on='time', how='left')
        df = df.rename(columns={'temperature_2m': 'outdoor_temp', 'relativehumidity_2m': 'outdoor_humidity'})
        df = df.drop(columns=['time'])
    except requests.exceptions.RequestException as e:
        print(f"  - Could not fetch weather data for {site_info['name']}: {e}")
        # Fill with default values if API fails
        df['outdoor_temp'] = 28.0
        df['outdoor_humidity'] = 75.0
        df['weather'] = 'Sunny'

    # --- Mall Activity Simulation ---
    holidays = get_holidays_2024()
    
    def daily_pattern(hour):
        if 8 <= hour < 12: return 0.1 + 0.4 * (hour - 8) / 4
        elif 12 <= hour < 20: return 0.5 + 0.5 * np.sin((hour - 12) * np.pi / 10)
        elif 20 <= hour < 22: return 1.0 - 0.9 * (hour - 20) / 2
        else: return 0.1

    df['activity_factor'] = df['timestamp'].dt.hour.apply(daily_pattern)
    
    # Apply multipliers for weekends, holidays, and special events
    df['date'] = df['timestamp'].dt.date
    is_weekend = df['timestamp'].dt.dayofweek >= 5
    is_payday_weekend = is_weekend & ( (df['timestamp'].dt.day.isin([14, 15, 16])) | (df['timestamp'].dt.day >= 28) )
    is_christmas_season = df['timestamp'].dt.month == 12
    
    df.loc[is_weekend, 'activity_factor'] *= 1.5
    df.loc[is_payday_weekend, 'activity_factor'] *= 1.2 # Extra boost on payday weekends
    df.loc[is_christmas_season, 'activity_factor'] *= 1.3 # General Christmas season boost
    
    # Apply specific holiday multipliers
    holiday_multiplier = df['date'].map(holidays).fillna(1.0)
    df['activity_factor'] *= holiday_multiplier
    df = df.drop(columns=['date'])

    # --- Data Generation ---
    n = len(df)
    df['voltage'] = np.random.normal(220, 1.5, n)
    df['headcount'] = (df['activity_factor'] * np.random.normal(5000, 500, n) + np.random.randint(50, 200, n)).astype(int).clip(0)
    df['current'] = (df['activity_factor'] * np.random.normal(3000, 300, n) + np.random.normal(50, 10, n)).clip(0)
    df['power'] = (df['voltage'] * df['current'] * 0.9) / 1000
    df['demand'] = df['power'] * np.random.normal(1.04, 0.01, n)
    df['energy'] = (df['power'] * 0.5).cumsum()
    df['indoor_temp'] = 23 - (df['outdoor_temp'] - 28) / 5 + np.random.normal(0, 0.2, n)
    df['indoor_humidity'] = 57 + (df['outdoor_humidity'] - 75) / 10 + np.random.normal(0, 0.5, n)
    
    df = df[['site', 'timestamp', 'voltage', 'current', 'power', 'demand', 
             'energy', 'outdoor_temp', 'indoor_temp', 'outdoor_humidity', 
             'indoor_humidity', 'headcount', 'weather']]
    
    for col in df.columns.drop(['site', 'timestamp', 'headcount', 'weather']):
        df[col] = df[col].round(1)

    return df

# --- Main Script Execution ---
if __name__ == "__main__":
    try:
        sites_df = pd.read_csv('sites.csv')
        all_sites_data = []
        
        print(f"Starting data generation for {len(sites_df)} sites for the year 2024...")

        for index, row in sites_df.iterrows():
            site_info = {'name': row['name'], 'lat': row['lat'], 'lng': row['lng']}
            print(f"({index + 1}/{len(sites_df)}) Generating data for: {site_info['name']}...")
            
            site_data = generate_mock_data(site_info, 2024)
            all_sites_data.append(site_data)
            
            print(f"  - Finished generating data for {site_info['name']}.")

        print("\nCombining data from all sites...")
        combined_df = pd.concat(all_sites_data, ignore_index=True)

        output_filename = "all_sites_mock_data_2024.csv"
        combined_df.to_csv(output_filename, index=False)
        
        print(f"\n✅ Mock data generation complete!")
        print(f"Combined data for all sites saved to '{output_filename}'")
        print(f"Total rows generated: {len(combined_df)}")

    except FileNotFoundError:
        print("Error: 'sites.csv' not found. Please make sure the file is in the same directory as the script.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
