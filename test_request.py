import requests
import json

# 테스트 요청
url = "http://localhost:8000/analyze"
data = {"shape": "rectangle", "color": "blue", "context": "메모 박스"}

try:
    response = requests.post(
        url, json=data, headers={"Content-Type": "application/json"}
    )
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"Error: {e}")
