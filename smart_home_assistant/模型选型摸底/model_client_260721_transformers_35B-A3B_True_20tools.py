"""使用 Transformers 直接调用本地模型"""
import ast
import json
import re
import time
import pandas as pd
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 模型路径配置
MODEL_PATH = "/opt/nas/p/decision/docker-env/agent_data/open_model/Qwen3.6-35B-A3B"


def load_model_and_tokenizer(model_path=None):
    """加载模型和 tokenizer（支持多卡）"""
    if model_path is None:
        model_path = MODEL_PATH

    print(f"[INFO] 正在加载模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="left"
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    model.eval()

    device = next(model.parameters()).device
    print(f"[INFO] 模型已加载，使用设备: {device}")
    return tokenizer, model, device


def parse_tool_calls(text: str) -> list[dict]:
    """
    解析 <tool_call>...</tool_call> 块，兼容两种格式：

    格式 1 (标准 JSON):
      <tool_call>{"name":"xxx", "arguments":{...}}</tool_call>

    格式 2 (Qwen3.6 原生标签):
      <tool_call>
      <function=fan.xxx>
      <parameter=turn_on_service>
      {"service":"turn_on","service_data":{...}}
      </parameter>
      </function>
      </tool_call>
    """
    tool_calls = []

    # 先提取 <tool_call>...</tool_call> 块
    tc_pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
    tc_matches = re.findall(tc_pattern, text, re.DOTALL)

    for tc_content in tc_matches:
        # ── 格式 2: Qwen3.6 原生 <function=xxx> 标签 ──
        func_pattern = r"<function\s*=\s*(\S+?)>"
        func_matches = re.findall(func_pattern, tc_content)
        if func_matches:
            func_name = func_matches[0]
            arguments = {}
            param_pattern = r"<parameter\s*=\s*(\S+?)>\s*(.*?)\s*</parameter>"
            param_matches = re.findall(param_pattern, tc_content, re.DOTALL)
            for param_name, param_val in param_matches:
                try:
                    arguments[param_name] = json.loads(param_val.strip())
                except json.JSONDecodeError:
                    arguments[param_name] = param_val.strip()
            tool_calls.append({"name": func_name, "arguments": arguments})
            continue

        # ── 格式 1: 标准 JSON ──
        try:
            tool_calls.append(json.loads(tc_content))
        except json.JSONDecodeError:
            try:
                import json5
                tool_calls.append(json5.loads(tc_content))
            except Exception:
                print(f"[WARN] 无法解析: {tc_content[:200]}")

    return tool_calls


def chat(model, tokenizer, query, tools=None, max_new_tokens=2048, temperature=0.7, enable_thinking=False):
    """执行对话，返回 (response_text, elapsed_ms)"""
    start_time = time.time()

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": query},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        return_tensors="pt",
        return_dict=True,
    )

    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.8,
            top_k=20,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_ids = outputs[0][input_ids.shape[1]:]
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

    elapsed_ms = (time.time() - start_time) * 1000

    return response_text, elapsed_ms


def strip_df_strings(df):
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    return df


def strip_strings(obj):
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
    all_tools_count = 20
    enable_thinking = True
    save_path = rf"/opt/nas/p/liwenyan/0_HA_测试_260717/output_data/260721_20工具/HA_简单意图_260720_{all_tools_count}工具结果_qwen3p6-35b-a3b_transformers_思维链{enable_thinking}.xlsx"
    file_path = r"/opt/nas/p/liwenyan/0_HA_测试_260717/GPT工具编排结果_处理后_fixed.xlsx"
    api_file = r"/opt/nas/p/liwenyan/0_HA_测试_260717/yoyo-smart-home-devices-list_with_services_260717.xlsx"

    tokenizer, model, device = load_model_and_tokenizer(MODEL_PATH)
    print(device)
    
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
        remain_df = api_df[~api_df["tool_en_name"].isin(selected_tool_names)]
        need_count = max(0, all_tools_count - len(real_tools_info))
        if need_count > 0 and not remain_df.empty:
            sampled_df = remain_df.sample(n=min(need_count, len(remain_df)))
            for _, api_row in sampled_df.iterrows():
                try:
                    tool_schema = json.loads(api_row["tool_api"])
                    real_tools_info.append(tool_schema)
                except Exception:
                    raise ValueError(f"解析失败: {api_row}")

        print(f"最终工具数量: {len(real_tools_info)}")
        # 打乱顺序
        random.shuffle(real_tools_info)

        all_tool_names = [tool["function"]["name"] for tool in real_tools_info]

        resp = None
        all_time = -1
        for retry_idx in range(max_retry):
            try:
                response_text, elapsed_ms = chat(
                    model=model,
                    tokenizer=tokenizer,
                    query=user_query,
                    tools=real_tools_info,
                    enable_thinking=enable_thinking
                )

                tool_calls = parse_tool_calls(response_text)

                if tool_calls:
                    resp = {
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{"type": "function", "function": tc} for tc in tool_calls]
                            }
                        }],
                        "usage": {"total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}
                    }
                else:
                    resp = {
                        "choices": [{
                            "message": {"role": "assistant", "content": response_text, "tool_calls": []}
                        }],
                        "usage": {"total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}
                    }

                if resp is not None:
                    all_time = elapsed_ms
                    break
            except Exception as e:
                print(f"第 {retry_idx + 1} 次调用失败: {e}")
            print(f"开始第 {retry_idx + 2} 次重试...")

        print(f"用户输入: {user_query}")
        print(f"模型响应: {resp}")

        tool_call_result = None
        try:
            tool_calls = resp["choices"][0]["message"]["tool_calls"]
            if tool_calls:
                tool_call_result = json.dumps(tool_calls, ensure_ascii=False)
            status = True
        except Exception:
            tool_call_result = None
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
