import requests

url = "http://127.0.0.1:5000/predict"   # IMPORTANT: /predict

data = {"review": "Very durable and good quality"}

response = requests.post(url, json=data)

print("Status Code:", response.status_code)
print("Raw Response:", response.text)   # See what server actually sends
