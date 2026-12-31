"""
过滤脚本：过滤出 service_data 中有二级参数的工具定义

检查逻辑：
1. 读取 JSONL 文件，每行是一个工具定义
2. 检查 function.parameters.properties -> {service_name} -> properties -> service_data -> properties
3. 如果 service_data.properties 不为空，说明有二级参数，保留该行
4. 输出到新的 JSONL 文件
"""
import json
import os


def filter_service_data(input_file: str, output_file: str):
    """
    过滤出 service_data 中有二级参数的工具定义

    Args:
        input_file: 输入 JSONL 文件路径
        output_file: 输出 JSONL 文件路径
    """
    total = 0
    kept = 0
    removed = 0

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    with open(input_file, "r", encoding="utf-8") as fin, \
         open(output_file, "w", encoding="utf-8") as fout:

        for line in fin:
            total += 1
            d = json.loads(line)
            func = d["function"]
            props = func["parameters"]["properties"]

            # 检查所有 service_name 的 service_data
            has_params = False
            for svc_name, svc_def in props.items():
                svc_data = svc_def["properties"].get("service_data", {})
                svc_data_props = svc_data.get("properties", {})
                if len(svc_data_props) > 0:
                    has_params = True
                    break

            if has_params:
                fout.write(line)
                kept += 1
            else:
                removed += 1

    print(f"总计: {total} 行")
    print(f"保留 (有二级参数): {kept} 行")
    print(f"移除 (无二级参数): {removed} 行")
    print(f"输出文件: {output_file}")


if __name__ == "__main__":
    input_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260730/with_services/smart_home_tool_api_260730_split.jsonl"
    output_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260730/with_services/smart_home_tool_api_260730_split_with_params.jsonl"
    filter_service_data(input_file, output_file)
