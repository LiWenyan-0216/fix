import os
from datetime import datetime
import pandas as pd


def get_tools_labels(
    input_path,
    sheet_names,
    domain_col="domain",
    tool_col="tool_en_name",
    dis_col="description",
    parameters_col="parameters",
    exclude_tools=None
):
    """
    从 configs Excel 中读取工具定义

    返回：
    [
        {
            "domain": xxx,
            "tool_en_name": xxx,
            "tool_description": xxx,
            "parameters": xxx
        },
        ...
    ]
    """
    tools = []
    exclude_tools = set(exclude_tools or [])

    # 打开工具配置 Excel
    xls = pd.ExcelFile(input_path)

    # 遍历指定 sheet
    for sheet_name in sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name)

        for _, row in df.iterrows():
            tool_name = str(row[tool_col]).strip()

            # 工具黑名单（configs 阶段直接过滤）
            if tool_name in exclude_tools:
                continue

            tool_info = {
                "domain": str(row[domain_col]).strip(),
                "tool_en_name": tool_name,
                "tool_description": str(row[dis_col]).strip(),
                "parameters": str(row[parameters_col]).strip()
            }
            tools.append(tool_info)

    return tools


# =====================================================
# 合并多个工具配置，并做强一致性校验
# =====================================================
def get_all_tools_labels(configs):
    """
    合并多个 configs 文件，保证工具定义一致性

    规则：
    - tool_en_name 全局唯一
    """
    all_tools = []
    seen = set()  # tool_en_name

    for config in configs:
        if len(config) == 2:
            input_path, sheet_names = config
            kwargs = {}
        elif len(config) == 3:
            input_path, sheet_names, kwargs = config
        else:
            raise ValueError(f"配置格式错误: {config}")

        # 读取单个 configs 文件
        tools = get_tools_labels(
            input_path=input_path,
            sheet_names=sheet_names,
            **kwargs
        )

        # 做强一致性校验
        for tool in tools:
            tool_name = tool["tool_en_name"]

            if tool_name in seen:
                raise ValueError(
                    f"检测到重复工具 tool_en_name：{tool_name}"
                )

            seen.add(tool_name)
            all_tools.append(tool)

    return all_tools


def db_data_gen(configs, output_path):
    """
    output_path:
      - 若以 .xlsx 结尾：直接作为输出文件路径
      - 否则：作为目录，自动生成带时间戳的 Excel
    """

    # 1. 读取并合并所有工具
    all_tool_labels = get_all_tools_labels(configs)

    # 2. 转成 DataFrame
    df = pd.DataFrame(all_tool_labels)

    # 3. 判断 output_path 是文件还是目录
    if output_path.lower().endswith(".xlsx"):
        output_excel_path = output_path
        output_dir = os.path.dirname(output_excel_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
    else:
        os.makedirs(output_path, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_excel_path = os.path.join(
            output_path,
            f"tool_labels_{ts}.xlsx"
        )

    # 4. 写 Excel
    df.to_excel(output_excel_path, index=False)
    print(f"✅ 工具数据已导出为 Excel：{output_excel_path}")


# =====================================================
# 入口
# =====================================================
if __name__ == "__main__":
    configs = [
        (
            r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/新工具0109.xlsx",
            ["system_control"],
            {
                "domain_col": "domain",
                "tool_col": "tool_en_name",
                "dis_col": "description",
                "parameters_col": "parameters",
                "exclude_tools": ["not_supported"]
            }
        )
    ]

    output_path = (
        r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/知识库数据_lwy.xlsx"
    )

    db_data_gen(configs, output_path)
