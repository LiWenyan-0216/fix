import json
import logging
import re
import time
import requests

logger = logging.getLogger(__name__)


def call_ai_api(query_prompt, model_name, model_value):
    """通用 AI 调用接口，根据 model_value 自动选择底层接口。

    Args:
        query_prompt: 查询 prompt
        model_name: 模型名称（用于统计）
        model_value: 模型的完整配置 {"mode": "xxx", "key": "xxx"}

    Returns:
        (rt_val, response_content, time_cost, status_code)
    """
    # 验证配置格式
    if not isinstance(model_value, dict):
        raise ValueError(f"model_value 必须是字典类型，实际类型: {type(model_value)}")
    mode = model_value.get("mode")
    if not mode:
        raise ValueError(f"model_value 必须包含 'mode' 字段，实际值: {model_value}")
    # 根据 mode 选择不同的接口
    if mode == "HISP":
        key = model_value.get("key")
        if not key:
            raise ValueError(f"{mode} model_value 必须包含 'key' 字段，实际值: {model_value}")
        return post_deepseek_v2(query_prompt, service_id=key)
    if mode == "HONOR_OPENAI":
        model = model_value.get("model")
        url = model_value.get("url")
        headers = model_value.get("headers")
        if not model or not url:
            raise ValueError(f"{mode} model_value 必须包含 'model' 'url' 字段，实际值: {model_value}")
        if not headers:
            return call_model_server(query_prompt, model=model,url=url)
        else:
            return call_model_server(query_prompt, model=model,url=url,headers=headers)
    else:
        # 未来可扩展支持其他模式（如 OpenAI、Anthropic 等）
        raise ValueError(f"不支持的 AI 接口模式: {mode}，请检查配置是否正确")

# 163f6e2ade3547838d6c2b1d294b11ee
# 3b0b1c576f644166ac61cb831cf7d392
# 5493bc0e54dc47f99347140f199215f4
# abc49e3d6dc1470bb0d0a8393cc642bb
# bd8a5330d0324116b30ae5a7de13da31
# # 3ae17c095f4a4addb274aa195e7271ea
# aa3399477883433f9f1552f7d54325cc
def post_deepseek_v2(query_prompt, service_id="3ae17c095f4a4addb274aa195e7271ea",
                     url_suffix="vlm/stream/query"):
    """调用第三方 AI 接口（HISP 模式）。
    Args:
        query_prompt: 查询 prompt
        service_id: 服务 ID
        url_suffix: URL 后缀
    Returns:
        (rt_val, response_content, time_cost, status_code)
    """
    url = "http://intelligent-dev-open.test.hihonor.com/aicloud/dispatcher/inquiry/v1/" + url_suffix
    # /aicloud/dispatcher/inquiry/v1/agent/stream/query 智能体查询接口
    # /aicloud/dispatcher/inquiry/v1/vlm/stream/query 大模型查询接口
    # /aicloud/dispatcher/inquiry/v1/vlm/content/stream/process 大模型内容处理接口
    # /aicloud/dispatcher/inquiry/v1/vlm/command/execute 大模型命令执行接口
    # /aicloud/dispatcher/inquiry/v1/vlm/file/upload 文件上传接口
    payload = json.dumps({
        "requestId": "66e1034a-b3ba-46d2-1232",
        "messages": [
            {"role": "user", "content": query_prompt}
        ],
        "serviceId": service_id,
        "session": {
            "cpSessionId": "606818017661693952"
        },
        "endpoint": {
            "device": {
                "base": {
                    "deviceType": "phone"
                },
                "developerOption": {
                    "debugMode": "on"
                }
            },
            "location": {
                "longitude": "116.301578",
                "latitude": "40.050262",
                "locationSystem": "WGS84"
            },
            "application": {
                "appInstallations": [
                    {
                        "pkg": "com.baidu.map",
                        "install": 1,
                        "versionName": "20.2.0"
                    }
                ]
            },
            "locale": "zh-CN",
            "countryCode": "CN",
            "timeZone": "GMT",
            "localTime": "213"
        }
    })
    headers = {
        'accessKey': '1000002',
        'x-trace-id': '66e1034a-b3ba-46d2-9212121212ssaaas',
        'ts': '1712457608539',
        'sign': 'OTY2MDJGQzQ0NERENDU0Mjk1NThCN0EzRTcyMTIxMzdGMDdBNUQ2RkNCRDY2QTQ4QkNDQ0QyNkFDODY0RTQ2OA==',
        'x-source': 'source',
        'x-target': 'target',
        'x-udid': '4A4CB253427A9C7AC13CBFC6A8F1396063962C71858BDA232D234079882025C1',
        'x-device-model': 'YOK-AN10',
        'x-sys-version': 'magicUI8.0',
        'x-app-pkg': 'com.hihonor.assistant',
        'x-app-version': 'magicUI8.0',
        'Content-Type': 'application/json'
    }
    start = time.time()
    response = requests.request("POST", url, headers=headers, data=payload, stream=True)
    response.raise_for_status()
    rt_val = ''
    raw_chunks = []
    # print(response.content.decode("utf-8"))
    for i in response.iter_lines():
        if not i:
            continue
        utf_str = i.decode('utf-8', errors='ignore').strip()
        raw_chunks.append(utf_str)
        # SSE格式: data:{json}
        if not utf_str.startswith("data:"):
            continue
        data_str = utf_str[5:].strip()
        # 流结束标记
        if data_str == "[DONE]":
            break
        try:
            obj = json.loads(data_str)
            # 实际格式: {"choice":{"message":{"hybridContent":{"commands":[{"body":{"text":"..."}}]}}}}
            commands = (
                obj.get("choice", {})
                   .get("message", {})
                   .get("hybridContent", {})
                   .get("commands", [])
            )
            if isinstance(commands, list):
                for cmd in commands:
                    text = cmd.get("body", {}).get("text", "")
                    if text:
                        rt_val += text
        except Exception as e:
            logger.warning(f"SSE解析失败 | error={e} | line={utf_str[:300]}")
            continue
    end = time.time()
    # print('****************post_deepseek****************')
    # print(rt_val)
    # print(f"时延：{end - start}")
    # print('****************post_deepseek****************')
    response_content = "\n".join(raw_chunks)
    return rt_val, response_content, end - start, response.status_code


def call_model_server(query_prompt: str, model='gpt-5.4',url="https://model-aigw-b.digital.hihonor.com/gpt-5.4/v1/chat/completions", headers=None):
    messages = [{"role": "user", "content": query_prompt}]
    payload = {
        "model": model,
        "stream": False,
        "messages": messages,
    }
    if headers:
        real_headers = headers
    else:
        real_headers = {
            "Authorization": "Bearer 4ebe76cbeca84dc9b8c439c9c457a4b8",
            "Content-Type": "application/json",
        }
    start = time.time()
    response = requests.post(url, headers=real_headers, json=payload)
    response.raise_for_status()
    end = time.time()
    response_json = response.json()
    rt_val = response_json.get("choices", [{}])[0].get("message", {}).get("content", "")
    response_content = response.text
    return rt_val, response_content, end - start, response.status_code


if __name__ == '__main__':
    # 百度千帆大模型(ernie-4.5-turbo-128k)	163f6e2ade3547838d6c2b1d294b11ee
    # 百度千帆大模型(ernie-speed-pro-128k)	3b0b1c576f644166ac61cb831cf7d392
    # 豆包大模型 (doubao-seed-2.0-lite)	5493bc0e54dc47f99347140f199215f4
    # 豆包大模型 (doubao-seed-2.0-mini)	abc49e3d6dc1470bb0d0a8393cc642bb
    # 豆包大模型 (doubao-seed-2.0-pro)	bd8a5330d0324116b30ae5a7de13da31
    # 阿里千问3.5plus大模型	3ae17c095f4a4addb274aa195e7271ea
    # 豆包大模型 (doubao-seed-2.0-lite-260428)	d2806d6c11794d75a7e3a8900528b7ec
    # 阿里deepseek-v4-flash	7221cae0c1da435c80b06820fd10cad7
    for i in range(10):
        print(f"======================={i}=====================")
        rt_val, _, time1, status_code = post_deepseek_v2(
            "你好",
            service_id="2215acd8ce124681a4ce0fbe4d407f98",
            url_suffix="vlm/stream/query"
        )
        print(rt_val)
