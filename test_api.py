import requests

# URL of your running Flask app
url = "http://127.0.0.1:5000/predict_yield"

# JSON data for yield prediction
data = {
    "avg_temp_c": 26,
    "total_rain_mm": 320,
    "soil_moisture_pct": 35,
    "fertilizer_kg_per_hectare": 60
}

# Send POST request
response = requests.post(url, json=data)

# Print the response
print(response.json())
