"""
工具召回 API 客户端

用法:
    python tool_recall_client.py <input.xlsx> [output.xlsx]

输入 Excel 列: query, 应召回工具
输出 Excel 列: query, 应召回工具, 实际召回工具, 改写Query, TOP15召回, TOP15未召回
"""

import json
import time
import hashlib
import hmac
import base64
from datetime import datetime
from urllib.parse import urlencode
import ast
import pandas as pd
import requests

# API 配置
API_BASE_URL = "http://aiplatac-pre-drcn.inner.cloud.hihonor.com/aicloud/newpa/v1/toolRecall"
HMAC_ACCESS_KEY = "tool_recall"
HMAC_SECRET = "tool_recall"  # 根据 Postman 配置，密钥就是 "tool_recall"
REQUEST_NONCE = "test_trace_id"
BUSINESS_SOURCE = "simulation"
SIMPLE_TASK = "false"
SLUG = "newpa"


def generate_hmac_signature(method, path, date_header):
    """
    生成 HMAC-SHA256 签名（与 Postman 脚本一致）

    根据 Postman 脚本构建 signingString:
    signingString = "POST" + "\n" + methodPath + "\n" + "" + "\n" + access_key + "\n" + date_header + "\n" + sighedHeaderString + "\n"

    其中 sighedHeaderString 是:
    X-HMAC-ALGORITHM:hmac-sha256
    X-HMAC-ACCESS-KEY:tool_recall
    x-request-nonce:test_trace_id
    """
    # 构建 signed headers 字符串
    signed_headers_list = [
        f"X-HMAC-ALGORITHM:hmac-sha256",
        f"X-HMAC-ACCESS-KEY:{HMAC_ACCESS_KEY}",
        f"x-request-nonce:{REQUEST_NONCE}"
    ]
    signed_headers_string = "\n".join(signed_headers_list)

    # 构建待签名字符串（与 Postman 脚本一致）
    signing_string = f"{method}\n{path}\n\n{HMAC_ACCESS_KEY}\n{date_header}\n{signed_headers_string}\n"

    print(f"[DEBUG] Signing String:\n{repr(signing_string)}")

    # 计算 HMAC-SHA256 签名
    signature_bytes = hmac.new(
        HMAC_SECRET.encode('utf-8'),
        signing_string.encode('utf-8'),
        hashlib.sha256
    ).digest()

    # Base64 编码（与 Postman 的 CryptoJS.enc.Base64.stringify 一致）
    signature_base64 = base64.b64encode(signature_bytes).decode('utf-8')

    return signature_base64


def call_tool_recall_api(query: str) -> dict:
    """
    调用工具召回 API

    Args:
        query: 用户查询

    Returns:
        API 响应字典
    """
    # 构建请求路径（用于签名）
    from urllib.parse import urlparse
    parsed = urlparse(API_BASE_URL)
    path = parsed.path  # "/aicloud/newpa/v1/toolRecall"

    timestamp = str(int(time.time()))
    date_header = datetime.utcnow().strftime("%a, %d %b %Y %H:%M:%S GMT")

    # 生成签名
    signature = generate_hmac_signature("POST", path, date_header)

    headers = {
        'x-timestamp': timestamp,
        'x-request-nonce': REQUEST_NONCE,
        'X-HMAC-ACCESS-KEY': HMAC_ACCESS_KEY,
        'X-HMAC-SIGNATURE': signature,
        'X-HMAC-ALGORITHM': 'hmac-sha256',
        'Date': date_header,
        'X-HMAC-SIGNED-HEADERS': 'X-HMAC-ALGORITHM;X-HMAC-ACCESS-KEY;x-request-nonce',
        'Content-Type': 'application/json'
    }

    data = {
        "businessSource": BUSINESS_SOURCE,
        "simpleTask": SIMPLE_TASK,
        "slug": SLUG,
        "messageList": [
            {
                "role": "user",
                "type": "text",
                "content": query
            }
        ]
    }

    print(f"[DEBUG] Headers: {headers}")
    print(f"[DEBUG] Data: {data}")

    response = requests.post(API_BASE_URL, headers=headers, json=data, timeout=30)
    response.raise_for_status()

    return response.json()


def extract_results(api_response: dict) -> tuple:
    """
    从 API 响应中提取结果

    Args:
        api_response: API 响应字典

    Returns:
        (实际召回工具列表, 改写Query列表, TOP15工具集合)
    """
    data = api_response.get("data", {})
    tool_list = data.get("toolList", [])
    sub_task_results = data.get("subTaskResults", [])

    # 实际召回工具：所有 toolName
    actual_tools = [t["toolName"] for t in tool_list]

    # 改写Query：每个 subTask
    rewritten_queries = [s["subTask"] for s in sub_task_results]

    # TOP15 = toolList 的前15个工具
    top15_tools = set(t["toolName"] for t in tool_list[:15])

    print(f"[DEBUG] tool_list count: {len(tool_list)}")
    print(f"[DEBUG] top15_tools: {top15_tools}")
    print(f"[DEBUG] actual_tools (first 10): {actual_tools[:10]}")

    return actual_tools, rewritten_queries, top15_tools


def process_excel(input_path: str, output_path: str = None):
    """
    处理 Excel 文件，调用 API 并生成结果

    Args:
        input_path: 输入 Excel 路径
        output_path: 输出 Excel 路径（可选）
    """
    if output_path is None:
        output_path = input_path.replace(".xlsx", "_result.xlsx")
    df = pd.read_excel(input_path, sheet_name="复杂模型")

    print(f"读取 {len(df)} 行数据")
    print(f"列名: {list(df.columns)}")

    results = []

    for idx, row in df.iterrows():
        query = row.get("query", "")
        expected_tools_str = row.get("应召回工具", "")

        print(f"\n[{idx + 1}/{len(df)}] Query: {query}")

        # 解析应召回工具（支持 Python list 格式和 JSON 格式）
        try:
            if expected_tools_str:
                # 尝试用 ast.literal_eval 解析 Python list 格式
                expected_tools = ast.literal_eval(expected_tools_str)
                if not isinstance(expected_tools, list):
                    expected_tools = []
            else:
                expected_tools = []
        except Exception:
            # 如果失败，尝试用 json.loads 解析
            try:
                expected_tools = json.loads(expected_tools_str) if expected_tools_str else []
            except (json.JSONDecodeError, TypeError):
                expected_tools = []

        # 调用 API
        try:
            response = call_tool_recall_api(query)
            actual_tools, rewritten_queries, top15_tools = extract_results(response)
            print(f"  实际召回: {len(actual_tools)} 个工具")
            print(f"  改写Query: {len(rewritten_queries)} 个")
        except Exception as e:
            print(f"  API 调用失败: {e}")
            actual_tools = []
            rewritten_queries = []
            top15_tools = set()

        # 计算 TOP15 召回和未召回
        top15_recall = [t for t in expected_tools if t in top15_tools]
        top15_not_recall = [t for t in expected_tools if t not in top15_tools]

        print(f"  TOP15召回: {top15_recall}")
        print(f"  TOP15未召回: {top15_not_recall}")

        results.append({
            "query": query,
            "应召回工具": expected_tools_str,
            "实际召回工具": json.dumps(actual_tools, ensure_ascii=False),
            "改写Query": json.dumps(rewritten_queries, ensure_ascii=False),
            "TOP15召回": json.dumps(top15_recall, ensure_ascii=False),
            "TOP15未召回": json.dumps(top15_not_recall, ensure_ascii=False)
        })

    # 保存结果
    result_df = pd.DataFrame(results)
    result_df.to_excel(output_path, index=False)
    print(f"\n结果已保存: {output_path}")


if __name__ == "__main__":
    # import sys
    #
    # if len(sys.argv) < 2:
    #     print("用法: python tool_recall_client.py <input.xlsx> [output.xlsx]")
    #     sys.exit(1)

    # input_path = sys.argv[1]
    # output_path = sys.argv[2] if len(sys.argv) > 2 else None

    input_path = r"D:\PythonCode\PhoneAgent\0_Skills\260721_七月主agent工具召回待确认\七月主agent工具召回待确认case.xlsx"
    output_path = r"D:\PythonCode\PhoneAgent\0_Skills\260721_七月主agent工具召回待确认\七月主agent工具召回待确认case_结果.xlsx"

    process_excel(input_path, output_path)
