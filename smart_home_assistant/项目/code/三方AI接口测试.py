import requests
import json


def req_minimax():
    # url = 'https://model-aigw-b.digital.hihonor.com/minimax-m2.7/v1/chat/completions'
    url = 'https://model-aigw-b.digital.hihonor.com/honor-llm/v1/chat/completions'
    payload = json.dumps({
        "model": "MiniMax-M2.7-SaaS",
        "messages": [

            {
                "role": "user",
                "content": "你好"
            }
        ],
        "stream": False,
        "n": 1
    })
    headers = {
        'x-timestamp': '{{timestamp}}',
        'Authorization': 'Bearer 4ebe76cbeca84dc9b8c439c9c457a4b8',
        'Content-Type': 'application/json'
    }

    response = requests.request("POST", url, headers=headers, data=payload)

    print(response.text)


def req_gpt5():
    # url = 'https://model-aigw-b.digital.hihonor.com/gpt-5.4/v1/chat/completions'
    url='https://model-aigw-b.digital.hihonor.com/minimax-m2.7/v1/chat/completions'
    payload = json.dumps({
        "model": "gpt-5.4",
        "messages": [

            {
                "role": "user",
                "content": "你好"
            }
        ],
        "stream": False,
        "n": 1
    })
    headers = {
        'x-timestamp': '{{timestamp}}',
        'Authorization': 'Bearer 4ebe76cbeca84dc9b8c439c9c457a4b8',
        'Content-Type': 'application/json'
    }

    response = requests.request("POST", url, headers=headers, data=payload)

    print(response.text)


def req_deepseekv4():
    # url = "https://model-aigw-b.digital.hihonor.com/honor-llm/v1/chat/completions"
    url='https://model-aigw-b.digital.hihonor.com/deepseek-v4-pro/v1/chat/completions'


    payload = json.dumps({
        "model": "deepseek-v4-pro",
        "messages": [

            {
                "role": "user",
                "content": "你好"
            }
        ],
        "stream": False,
        "n": 1
    })
    headers = {
      'x-timestamp': '{{timestamp}}',
      'Authorization':'Bearer 4ebe76cbeca84dc9b8c439c9c457a4b8',
      'Content-Type': 'application/json'
    }

    response = requests.request("POST", url, headers=headers, data=payload)

    print(response.text)

if __name__ == "__main__":
    # req_gpt5()
    # req_minimax()
    req_deepseekv4()