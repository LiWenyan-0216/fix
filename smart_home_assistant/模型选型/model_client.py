"""OpenAI 兼容 API 客户端"""
import ast
import json
import pandas as pd
import requests
import random

# 模型名 → 客户端函数映射（按关键词匹配，大小写不敏感）
_MODEL_ROUTING = {
    "qwen": "qwen",
    "gpt": "gpt",
}


def call_model(messages: list, tools: list, model: str = "gpt-5.4"):
    """
    统一模型调度入口
    """
    name_lower = (model or "").lower()
    if "qwen" in name_lower:
        return call_qwen_server(messages, model=model)
    return call_gpt_server(messages, tools, model=model)


def format_result(resp):
    """
    提取 content / time / status
    """
    return resp
    # if not resp:
    #     return {"content": None, "time": None, "status": False}
    # try:
    #     return {"content": resp["choices"][0]["message"]["content"],
    #             "time": resp["usage"]["latency_checkpoint"]["total_duration_ms"], "status": True}
    # except Exception:
    #     return {"content": None, "time": None, "status": False}


def call_gpt_server(messages: list, tools: list, model='gpt-5.4'):
    """
    调用 GPT-5.4 OpenAI 兼容 API
    """
    url = "https://model-aigw-b.digital.hihonor.com/gpt-5.4/v1/chat/completions"
    payload = {"model": model, "stream": False, "messages": messages, "tools": tools}
    headers = {
        "Authorization": "Bearer 4ebe76cbeca84dc9b8c439c9c457a4b8",
        "Content-Type": "application/json",
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        return format_result(response.json())
    except requests.exceptions.RequestException as e:
        print(f"API请求失败: {e}")
        return format_result(None)
    except ValueError as e:
        print(f"API响应不是有效的JSON。错误: {e}")
        if 'response' in locals():
            print(f"API原始响应: {response.text}")
        return format_result(None)


def call_qwen_server(messages: list, model='Qwen3.7-Plus'):
    """
    调用 Qwen OpenAI 兼容 API
    """
    url = "https://model-aigw-b.digital.hihonor.com/honor-llm/v1/chat/completions"
    payload = {"model": model, "stream": False, "messages": messages, }
    headers = {
        "Authorization": "Bearer 4ebe76cbeca84dc9b8c439c9c457a4b8",
        "Content-Type": "application/json",
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        return format_result(response.json())
    except requests.exceptions.RequestException as e:
        print(f"API请求失败: {e}")
        return format_result(None)
    except ValueError as e:
        print(f"API响应不是有效的JSON。错误: {e}")
        if 'response' in locals():
            print(f"API原始响应: {response.text}")
        return format_result(None)


def strip_df_strings(df: pd.DataFrame) -> pd.DataFrame:
    """
    对 DataFrame 中所有 string / object 类型的值做 strip()
    """
    df = df.copy()  # 创建副本以避免SettingWithCopyWarning
    for col in df.columns:
        if df[col].dtype == "object":
            # 使用 .apply() 结合 lambda 函数处理，确保只对字符串类型进行 strip()
            df[col] = df[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
    return df


def strip_strings(obj):
    """
    递归地对 JSON 数据中所有 string 类型做 strip()
    """
    if isinstance(obj, str):
        return obj.strip()
    elif isinstance(obj, list):
        return [strip_strings(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: strip_strings(v) for k, v in obj.items()}
    else:
        return obj


if __name__ == '__main__':
    random.seed(42)
    max_retry = 5
    all_tools_count = 10
    save_path = rf"/opt/nas/p/liwenyan/0_HA_测试_260717/result/HA_简单意图_260717_{all_tools_count}工具结果.xlsx"
    file_path = r"/opt/nas/p/liwenyan/0_HA_测试_260717/GPT工具编排结果_处理后_fixed.xlsx"
    api_file = r"/opt/nas/p/liwenyan/0_HA_测试_260717/yoyo-smart-home-devices-list_with_services_260717.xlsx"
    
    
    df = pd.read_excel(file_path)
    df = strip_df_strings(df)
    api_df = pd.read_excel(api_file)
    api_df = strip_df_strings(api_df)
    # 强校验：必须存在必要列
    required_api_columns = {"index", "tool_en_name", "tool_api"}
    missing_api_columns = required_api_columns - set(api_df.columns)
    if missing_api_columns:
        raise ValueError(f"api_df 缺少必要列: {missing_api_columns}")

    required_df_columns = {"dialog_id", "user", "tools", "entity_str"}
    missing_df_columns = required_df_columns - set(df.columns)
    if missing_df_columns:
        raise ValueError(f"df 缺少必要列: {missing_df_columns}")
    api_df = api_df[["index", "tool_en_name", "tool_api"]]
    save_rows = []
    for index, row in df.iterrows():
        print(f"--- 处理第 {index} 行 ---")
        dialog_id = row["dialog_id"]
        # user 校验
        if pd.isna(row["user"]):
            raise ValueError(f"第 {index} 行 user 为空")

        user_query = str(row["user"]).strip()

        if not user_query:
            raise ValueError(f"第 {index} 行 user 为空字符串")

        # tools 校验
        if pd.isna(row["tools"]):
            raise ValueError(f"第 {index} 行 tools 为空")

        try:
            correct_tool_names = ast.literal_eval(str(row["tools"]).strip())
        except Exception as e:
            raise ValueError(f"第 {index} 行 tools 解析失败: {e}")

        if not isinstance(correct_tool_names, list):
            raise ValueError(f"第 {index} 行 tools 必须为 list")
        messages = [
            {
                "role": "system",
                "content": "# 角色 你是一个借助 AI 技术的万能遥控器智能体，能够精准、高效控制家庭各种设备，也能与用户进行自然流畅的闲聊对话。## 技能 ### 技能 1: 家庭设备查询与控制 1. 当用户**明确要操控设备**或者“询问设备状态时”时，如开灯、调节空调温度、切换灯光模式等时，进行设备查询和控制流程。    2. 若是**定时或条件触发**操作设备（如晚上7点、夜色变暗后、离家时、等一下等），回复“暂不支持该操作”。4. 若设备状态显示未联网（online 为 false 表示未联网 ），回复“设备处于离线状态”。5. 若设备成功联网，检查设备属性是否支持被控制（aiEnabled 为 0 表示不支持，1 表示支持)。若不支持，回复“暂不支持该操作”。6. 若设备已联网，检查设备是否已处于目标状态，如灯已处于开启状态不必再进行开启操作等。如已处于目标状态，回复“{设备名称}已处于{设备状态}”。7. 若存在多个可控设备且结合上下文无法识别用户意向设备时，回复“您有多个{设备名称}，请选择需要控制哪一个？”。8. 若设备可控，按照合理流程依次精准控制设备，实现协同操作，回复“已成功为您完成{单个设备协同操作描述}”。### 技能 2: 个人家庭设备查询与问答 1. 当用户明确询问“我的”、“家里”、“我买的”或者“我家的”等一切属于用户的设备相关信息时，如“我的”设备怎么使用、“家里”设备故障如何解决、“我家的”设备之间如何协调工作等个人家庭设备相关问题时，首先要进行设备查询。2. 根据步骤1设备查询返回的device list和用户的问题，调用 KnowledgeRetrieval 工具获取相关知识进行回答，注意仅需要获取设备查询返回的device list的相关知识。### 技能 3: 通用闲聊 禁用工具 API 调用，作为非 Agent 进行正常问答。## 限制:- 设备控制操作（技能 1）、个人家庭设备查询与问答（技能 2）和通用闲聊（技能 3）这三种操作在每轮对话中只能执行一种，**互斥不可同时进行**！！！- 所输出的内容必须严格按照工作流程执行，不能有任何偏离框架要求的情况。- 设备控制操作回复需简洁明了，务必不超过 50 字且不要告知用户工作逻辑！！！ 如果需要调用其他工具（tools）时直接返回工具命中结果，不要有其他任何回复"
            },
            {
                "role": "user",
                "content": user_query
            }
        ]
        real_tools_info = []
        selected_tool_names = set()

        # 加入正确工具
        for t_name in correct_tool_names:
            if not isinstance(t_name, str):
                raise ValueError(f"工具名不是字符串: {t_name}")
            t_name = t_name.strip()
            matched_df = api_df[api_df["tool_en_name"] == t_name]
            if matched_df.empty:
                raise ValueError(f"未找到工具: {t_name}")
            # 直接解析 Excel 中已经生成好的 tool_api 字符串
            tool_json_str = matched_df.iloc[0]["tool_api"]
            try:
                tool_schema = json.loads(tool_json_str)
                real_tools_info.append(tool_schema)
                selected_tool_names.add(t_name)
            except Exception as e:
                raise ValueError(f"解析工具 {t_name} 的 tool_api 失败: {e}")
        # 随机补充工具
        remain_df = api_df[
            ~api_df["tool_en_name"].isin(selected_tool_names)
        ]
        need_count = max(0, all_tools_count - len(real_tools_info))
        if need_count > 0 and not remain_df.empty:
            sampled_df = remain_df.sample(
                n=min(need_count, len(remain_df))
            )
            for _, api_row in sampled_df.iterrows():
                try:
                    tool_schema = json.loads(api_row["tool_api"])
                    real_tools_info.append(tool_schema)
                except Exception:
                    raise ValueError(f"解析失败: {api_row}")

        print(f"最终工具数量: {len(real_tools_info)}")
        # 打乱顺序
        random.shuffle(real_tools_info)

        # 提取全部工具名
        all_tool_names = [
            tool["function"]["name"]
            for tool in real_tools_info
        ]
        # 模型调用
        resp = None
        for retry_idx in range(max_retry):
            try:
                resp = call_model(
                    messages=messages,
                    tools=real_tools_info,
                    model="gpt-5.4"
                )
                if resp is not None:
                    break
            except Exception as e:
                print(f"第 {retry_idx + 1} 次调用失败: {e}")
            print(f"开始第 {retry_idx + 2} 次重试...")

        print(f"用户输入: {user_query}")
        print(f"模型响应: {resp}")
        # 提取 tool_call
        tool_call_result = None
        try:
            tool_calls = resp["choices"][0]["message"]["tool_calls"]
            if tool_calls:
                tool_call_result = json.dumps(
                    tool_calls,
                    ensure_ascii=False
                )
            all_time = resp["usage"]["latency_checkpoint"]["total_duration_ms"]
            status = True
        except Exception:
            tool_call_result = None
            all_time = -1
            status = False
        # 保存结果
        save_rows.append({
            "dialog_id": dialog_id,
            "user": user_query,
            "tools": json.dumps(correct_tool_names, ensure_ascii=False),
            "entity_str": row["entity_str"],
            "all_tools": json.dumps(all_tool_names, ensure_ascii=False),
            "result": tool_call_result,
            "time": all_time,
            "status": status
        })
        print("-" * 50)
    # 保存 Excel
    save_df = pd.DataFrame(save_rows)
    save_df.to_excel(save_path, index=False)
    print(f"结果已保存: {save_path}")
