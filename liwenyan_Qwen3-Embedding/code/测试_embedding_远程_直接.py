import requests
import json
import time

def call_qwen3_embedding():
    """
    调用 qwen3-embedding 接口，获取文本向量
    """

    url = "http://mlplatform-model-access.test.hihonor.com/qwen3-embedding-ah/v1/embeddings"

    headers = {
        "Content-Type": "application/json",
        "accessKey": "407B51A40C1468EB",
        "ts": "1772179447564",
        "sign": "QjE5OENEMUMyQTJFMkM5QjA2Q0ZDRUVDRDA5NUI0QUVGMTM2NEE2OERGQzI2MDc1NDk1RjJCRDk2NjU5NTYyOA=="
    }

    payload = {
        "model": "qwen3-embedding",
        "input": ["打开蓝牙"]
    }

    response = requests.post(
        url=url,
        headers=headers,
        data=json.dumps(payload),
        timeout=30
    )

    response.raise_for_status()
    response_json = response.json()

    embedding = response_json["data"][0]["embedding"]

    return embedding



if __name__ == "__main__":
    print(call_qwen3_embedding()[:5])