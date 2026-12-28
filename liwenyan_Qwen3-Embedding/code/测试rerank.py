# import requests

# url = "http://localhost:8000/v1/chat/completions"
# headers = {
#     "Content-Type": "application/json"
# }
# data = {
#     "instruct": "Given the user request and the tool’s functional description, determine whether the tool can accomplish the user’s request.",
#     "query": "开启省电模式",
#     "document": "本工具支持对电量进行操作，支持设置、查询、打开或关闭电量相关功能。包括查询电量的使用情况，剩余电量的查询，使用模式的切换(性能模式:提升设备性能，增加电量使用;省电模式:关闭部分功能，减少电量消耗;超级省电模式:关闭大部分功能，极限省电。)。以及电量百分比显示在电池内或电池外。"
# }

# response = requests.post(url, headers=headers, json=data)
# print(response.json())


# import requests
# from jinja2 import Template

# TEMPLATE = """<|im_start|>system
# Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
# <|im_start|>user
# <Instruct>: {{ instruct }}
# <Query>: {{ query }}
# <Document>: {{ document }}<|im_end|>
# <|im_start|>assistant
# <think>

# </think>
# """

# prompt = Template(TEMPLATE).render(
#     instruct="Given the user request and the tool’s functional description, determine whether the tool can accomplish the user’s request.",
#     query="开启省电模式",
#     document="本工具支持对电量进行操作，支持设置、查询、打开或关闭电量相关功能。包括查询电量的使用情况，剩余电量的查询，使用模式的切换(性能模式:提升设备性能，增加电量使用;省电模式:关闭部分功能，减少电量消耗;超级省电模式:关闭大部分功能，极限省电。)。以及电量百分比显示在电池内或电池外。"
# )

# data = {
#     "messages": [
#         {
#             "role": "user",
#             "content": prompt
#         }
#     ],
#     "temperature": 0,
#     "max_tokens": 2
# }

# resp = requests.post("http://localhost:8000/v1/chat/completions", json=data)
# print(resp.json())


import requests
from jinja2 import Template

TEMPLATE = """<|im_start|>system
Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
<|im_start|>user
<Instruct>: {{ instruct }}
<Query>: {{ query }}
<Document>: {{ document }}<|im_end|>
<|im_start|>assistant
<think>

</think>"""
prompt = Template(TEMPLATE).render(
    instruct="Given the user request and the tool’s functional description, determine whether the tool can accomplish the user’s request.",
    query="开启省电模式",
    document="该工具提供对设备电源状态与屏幕状态的控制功能。支持设备的开机、关机、重启、待机、休眠、灭屏、亮屏、锁屏等基础操作，并可在需要时结合时间设置、二次确认或指定应用执行相关操作。"
)
data = {
    "prompt": prompt,
    "temperature": 0,
    "max_tokens": 2      # ✅ 只给 1 token
}
resp = requests.post(
    "http://localhost:8000/v1/completions",
    json=data
)
print(resp.json())
