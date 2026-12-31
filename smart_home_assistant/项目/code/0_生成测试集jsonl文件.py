"""
生成测试集 jsonl 文件脚本：把测试集 Excel 转换为支持多实体的推理测试集格式 JSONL。

逻辑借鉴 0_文件转换_V2.py 的 generate_inference_json：
- 从工具定义 JSON 构建 entityId -> tool_def 映射；
- 解析每行 need_retrieval_tools，构造候选工具定义列表；
- 用 tokenizer.apply_chat_template 生成 prompt_string；
- 输出 json（一个大数组）。
"""
import json
import ast
import os

import pandas as pd
from transformers import AutoTokenizer

from prompt import *
from util import *



def load_tool_api_map(tools_file):
    """作用：从工具定义 JSON 构建 {entityId: tool_def} 映射。"""
    with open(tools_file, "r", encoding="utf-8") as f:
        tools = json.load(f)
        tools = strip_strings(tools)
    names = [t["function"]["name"] for t in tools]
    if len(names) != len(set(names)):
        raise ValueError("工具定义中存在重复工具")
    return {t["function"]["name"]: t for t in tools}


def convert_test_to_jsonl(
    excel_path,
    tools_file,
    output_jsonl,
    system_prompt,
    model_path,
    enable_thinking=False,
    sheet_names=None,
):
    """
    作用：把测试集 Excel 转换为推理测试集 JSON（支持多实体）。

    参数：
        excel_path: 测试集 Excel 路径（需含 dialog_id/user/tools/entity_str/need_retrieval_tools 列）
        tools_file: 工具定义 JSON 路径
        output_jsonl: 输出 JSON 路径
        system_prompt: 提示词
        model_path: 模型路径（用于加载 tokenizer），必填
        enable_thinking: 是否启用 thinking 模式
        sheet_names: 要处理的 sheet 名列表，默认 None 表示所有 sheet
    """
    # 1. 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # 2. 构建工具定义映射
    tool_api_map = load_tool_api_map(tools_file)

    # 3. 读取所有 sheet
    xl = pd.ExcelFile(excel_path)
    all_sheets = xl.sheet_names
    if sheet_names is None:
        sheet_names = all_sheets

    results = []
    for sn in sheet_names:
        if sn not in all_sheets:
            raise ValueError(f"sheet 不存在: {sn}，可用 sheet: {all_sheets}")
        df = pd.read_excel(excel_path, sheet_name=sn)
        df = strip_df_strings(df)
        for index, row in df.iterrows():
            dialog_id = row["dialog_id"]
            if hasattr(dialog_id, "item"):
                dialog_id = dialog_id.item()
            user = row["user"]
            tools = row["tools"]
            entity_str = row["entity_str"]
            need_retrieval_tools = ast.literal_eval(row["need_retrieval_tools"])

            # 构造候选工具定义列表
            tools_list = []
            for entity_id in need_retrieval_tools:
                if entity_id not in tool_api_map:
                    raise ValueError(f"[{sn}] 第 {index} 行工具 '{entity_id}' 不在工具定义中")
                tools_list.append(tool_api_map[entity_id])

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ]

            prompt_string = tokenizer.apply_chat_template(
                messages,
                tools=tools_list,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )

            results.append({
                "dialog_id": dialog_id,
                "messages": messages,
                "prompt_string": prompt_string,
                "tools": tools,
                "need_retrieval_tools": need_retrieval_tools,
                "entity_str": entity_str,
            })

    # 4. 写 json（一个大数组）
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"完成：共 {len(results)} 条 -> {output_jsonl}")
    return output_jsonl


if __name__ == "__main__":
    excel_path = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/测试集V6.xlsx"
    tools_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json"
    model_path = r"/opt/tools/resource/easy_model/model/Qwen3.5-35B-A3B"
    enable_thinking = False

    sheet_names = ["95条-20候选工具"]
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/测试集V6json/测试集V6_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    sheet_names = ["service_data不为空"]
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/测试集V6json/测试集V6_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    sheet_names = ["mgr_删label错和模糊"]
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/测试集V6json/测试集V6_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    sheet_names = ["mgr_修label错删模糊"]
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/测试集V6json/测试集V6_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    sheet_names = ["模糊集"]
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/测试集V6json/测试集V6_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    sheet_names = ["实体不存在_test"]
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/测试集V6json/测试集V6_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    sheet_names = ["模糊Query_test"]
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/测试集V6json/测试集V6_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    sheet_names = ["多实体_test"]
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260828/测试集V6json/测试集V6_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)


    # excel_path = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str/测试集V5_已修正entity_str.xlsx"
    # tools_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json"
    # model_path = r"/opt/tools/resource/easy_model/model/Qwen3.5-35B-A3B"
    # enable_thinking = False

    # sheet_names = ["95条-20候选工具"]
    # output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str/测试集V5_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    # convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    # sheet_names = ["service_data不为空"]
    # output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str/测试集V5_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    # convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    # sheet_names = ["mgr_删label错和模糊"]
    # output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str/测试集V5_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    # convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    # sheet_names = ["mgr_修label错删模糊"]
    # output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str/测试集V5_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    # convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    # sheet_names = ["模糊集"]
    # output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str/测试集V5_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    # convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    # sheet_names = ["模糊Query_test"]
    # output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str/测试集V5_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    # convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    # sheet_names = ["设备不存在_test"]
    # output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str/测试集V5_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    # convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)

    # sheet_names = ["功能不存在_test"]
    # output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5json-已修正entity_str/测试集V5_{sheet_names[0]}_inference_{enable_thinking}_20tools_P4.json"
    # convert_test_to_jsonl(excel_path, tools_file, output_jsonl, SYSTEM_PROMPT_V4, model_path, enable_thinking, sheet_names)