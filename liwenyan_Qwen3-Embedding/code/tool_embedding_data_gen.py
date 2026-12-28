# 捋一下，我需要把数据处理成什么样子
# 两个文件
# 一个是训练集,训练集是json,训练集长这样
# {"messages": [{"role": "user", "content": 用户问题}], "positive_messages": [[{"role": "user", "content": 正确工具的描述}]], "negative_messages": [[{"role": "user", "content": 错误工具的描述}], [{"role": "user", "content": 错误的工具描述}]]}
#
# 一个是测试集，测试集是excel，测试集长这样
# user	tools
# 把连续对话关掉	['assistant']
#
# 输入数据 data_path configs output_path test_ratio
import json
import math
import os
import random
from datetime import datetime

import pandas as pd


# =====================================================
# 反查工具是否在原始数据中出现
# =====================================================
def check_tools_in_excel(
        excel_path,
        tools_to_check,
        tool_col="tool"
):
    """
    遍历 excel_path 中的所有 sheet，检查是否包含指定 tools

    返回结构：
    {
        tool_name: {
            "found": bool,        # 是否在原始数据中出现过
            "sheets": [sheet...]  # 出现在哪些 sheet
        }
    }
    """
    # 打开主数据 Excel（多 sheet）
    xls = pd.ExcelFile(excel_path)

    # 初始化反查结果，默认全部“未出现”
    result = {
        tool: {"found": False, "sheets": []}
        for tool in tools_to_check
    }

    # 遍历每一个 sheet
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name)

        # 如果该 sheet 没有 tool 列，直接跳过
        if tool_col not in df.columns:
            continue

        # tool 列转成字符串，防止 nan / 空格问题
        tool_series = df[tool_col].astype(str).str.strip()

        # 对每一个需要反查的 tool 做精确匹配
        for tool in tools_to_check:
            if tool in tool_series.values:
                result[tool]["found"] = True
                result[tool]["sheets"].append(sheet_name)

    return result


# =====================================================
# 从工具 Excel 中读取工具标签（支持黑名单）
# =====================================================
def get_tools_labels(
        input_path,
        sheet_names,
        domain_col="domain",
        tool_col="tool_en_name",
        dis_col="description",
        exclude_tools=None
):
    """
    从 configs Excel 中读取工具定义

    返回：
    [
        {
            "domain": xxx,
            "tool_name": xxx,
            "description": xxx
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
                "tool_name": tool_name,
                "description": str(row[dis_col]).strip()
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
    - (domain, tool_name) 唯一
    - 如果同一个 (domain, tool_name) 的 description 不一致，直接报错
    """
    all_tools = []
    seen = {}  # (domain, tool_name) -> description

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
            key = (tool["domain"], tool["tool_name"])
            desc = tool["description"]

            if key not in seen:
                seen[key] = desc
                all_tools.append(tool)
            else:
                # 同一 domain + tool，但 description 不一致 → 直接失败
                if seen[key] != desc:
                    raise ValueError(
                        f"检测到重复工具但 description 不一致：\n"
                        f"domain   : {tool['domain']}\n"
                        f"tool_name: {tool['tool_name']}\n"
                        f"已有 desc: {seen[key]}\n"
                        f"当前 desc: {desc}"
                    )

    return all_tools


# =====================================================
# 主流程：数据整理 & 反查
# =====================================================
def tool_embedding_data_gen(data_path, configs, output_path, test_ratio=0.1):
    # 创建输出目录
    os.makedirs(output_path, exist_ok=True)

    # 时间戳，用于区分多次输出
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_xlsx = os.path.join(output_path, f"output_{time_str}.xlsx")
    output_train_json = os.path.join(output_path, f"output_train_{time_str}.json")
    output_test_xlsx = os.path.join(output_path, f"output_test_{time_str}.xlsx")

    # =================================================
    # 1. 读取并校验所有工具 configs
    # =================================================
    all_tool_labels = get_all_tools_labels(configs)
    # print(all_tool_labels)
    print(f"共{len(all_tool_labels)}个工具")

    # tool_name -> [tool_info...]（支持多 domain）
    tool_name_map = {}
    for tool in all_tool_labels:
        tool_name_map.setdefault(tool["tool_name"], []).append(tool)
    # print(tool_name_map)

    # =================================================
    # 2. 读取主数据（训练数据源）
    # =================================================
    xls = pd.ExcelFile(data_path)
    print(f"data_path 共 {len(xls.sheet_names)} 个 sheet")

    # 单 domain 命中的有效样本
    single_tool_rows = []

    # 多 domain 工具（仅记录，不进入训练）
    multi_tool_set = set()

    # 已在训练数据中命中过的 tool（单 domain）
    assigned_tool_names = set()

    total_raw_count = 0

    # =================================================
    # 3. 遍历主数据每一个 sheet
    # =================================================
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name)

        sheet_raw_count = len(df)
        total_raw_count += sheet_raw_count

        before_keep_count = len(single_tool_rows)

        # 遍历每一行主数据
        for _, row in df.iterrows():
            tool_name = row.get("tool")

            # tool 为空直接跳过
            if pd.isna(tool_name):
                continue

            tool_name = str(tool_name).strip()

            # 不在 configs 中定义的工具直接跳过
            if tool_name not in tool_name_map:
                continue

            matched_tools = tool_name_map[tool_name]

            # -----------------------------
            # 单 domain 工具（主路径）
            # -----------------------------
            if len(matched_tools) == 1:
                tool_info = matched_tools[0]
                single_tool_rows.append({
                    "sheet_name": sheet_name,
                    "dialog_id": row.get("dialog_id"),
                    "round_id": row.get("round_id"),
                    "user": str(row.get("user")).strip(),
                    "tool_name": tool_name,
                    "domain": str(tool_info["domain"]).strip(),
                    "description": str(tool_info["description"]).strip()
                })
                assigned_tool_names.add(tool_name)

            # -----------------------------
            # 多 domain 工具（隔离）
            # -----------------------------
            else:
                for tool_info in matched_tools:
                    multi_tool_set.add((tool_info["domain"], tool_name))

        after_keep_count = len(single_tool_rows)
        sheet_keep_count = after_keep_count - before_keep_count

        print(
            f"{sheet_name:<31} | "
            f"本sheet原始 {sheet_raw_count:6d} 条 | "
            f"保留 {sheet_keep_count:6d} 条 | "
            f"原始累计 {total_raw_count:8d} 条 | "
            f"累计保留 {after_keep_count:6d} 条"
        )

    # =================================================
    # 4. 整理 DataFrame
    # =================================================
    single_df = pd.DataFrame(single_tool_rows)
    multi_df = pd.DataFrame(
        list(multi_tool_set),
        columns=["domain", "tool_name"]
    )

    # =================================================
    # 5. 未使用工具反查（domain 从 configs 保留）
    # =================================================
    unassigned_domain_tools = {
        (tool["domain"], tool["tool_name"])
        for tool in all_tool_labels
        if tool["tool_name"] not in assigned_tool_names
    }

    tools_to_check = sorted({tool for _, tool in unassigned_domain_tools})

    check_result = check_tools_in_excel(
        excel_path=data_path,
        tools_to_check=tools_to_check,
        tool_col="tool"
    )

    check_rows = []
    for domain, tool_name in sorted(unassigned_domain_tools):
        info = check_result.get(tool_name, {})
        check_rows.append({
            "domain": domain,
            "tool_name": tool_name,
            "found_in_data": info.get("found", False),
            "sheets": ",".join(info.get("sheets", []))
        })

    check_df = pd.DataFrame(check_rows)

    # =================================================
    # 6. 输出 Excel
    # =================================================
    with pd.ExcelWriter(output_xlsx, engine="xlsxwriter") as writer:
        single_df.to_excel(writer, sheet_name="工具命中汇总", index=False)
        multi_df.to_excel(writer, sheet_name="异常_tool重复", index=False)
        check_df.to_excel(writer, sheet_name="未分派原因分析", index=False)

    print(f"\n✅ 数据已生成：{output_xlsx}")
    print(f"✅ 工具命中汇总数：{len(single_df)}")
    print(f"✅ 异常重复工具数：{len(multi_df)}")
    print(f"✅ 未使用工具数：{len(check_df)}")
    print(f"✅ 被选中的工具总数：{len(assigned_tool_names)}")

    # =================================================
    # 7. 控制台最终判断（与 trans_excel 风格一致）
    # =================================================
    out_xls = pd.ExcelFile(output_xlsx)
    print("\ntrans_excel finished.")
    print(f"output_xlsx 共 {len(out_xls.sheet_names)} 个 sheet")

    print("\n【未分派 domain + tool 最终判断】")
    for domain, tool in sorted(unassigned_domain_tools):
        info = check_result.get(tool, {})
        if not info.get("found"):
            print(f"❌ {domain} | {tool} —— 原始数据中从未出现")
        else:
            print(f"⚠️ {domain} | {tool} —— 出现过，sheet = {info['sheets']}")

    # =================================================
    # 8. 生成训练集 / 测试集（按 domain + tool 分桶）
    # =================================================
    def build_negative_pool(df):
        pool = {}
        for _, r in df.iterrows():
            pool[(r["domain"], r["tool_name"])] = r["description"]
        return pool

    def sample_negative_desc(pool, current_key, num_negatives=10, rng=None):
        rng = rng or random
        candidates = [
            desc for key, desc in pool.items()
            if key != current_key
        ]
        if not candidates:
            return []
        return rng.sample(candidates, min(num_negatives, len(candidates)))

    rng = random.Random(42)
    train_rows = []
    test_rows = []

    for (domain, tool), group in single_df.groupby(["domain", "tool_name"]):
        rows = group.to_dict("records")
        rng.shuffle(rows)

        n = len(rows)
        # test_n = max(1, int(math.floor(n * test_ratio)))
        # 改为四舍五入
        test_n = max(1, int(round(n * test_ratio)))
        if test_n <= 1:
            # test_rows.extend(rows)
            train_rows.extend(rows)
            continue
        test_rows.extend(rows[:test_n])
        train_rows.extend(rows[test_n:])

    negative_pool = build_negative_pool(single_df)
    train_json = []

    for r in train_rows:
        neg_descs = sample_negative_desc(
            negative_pool,
            (r["domain"], r["tool_name"]),
            num_negatives=10,
            rng=rng
        )

        if not r["user"] or not neg_descs:
            continue

        train_json.append({
            "messages": [{"role": "user", "content": r["user"]}],
            "positive_messages": [[{"role": "user", "content": r["description"]}]],
            "negative_messages": [
                [{"role": "user", "content": d}] for d in neg_descs
            ]
        })

    with open(output_train_json, "w", encoding="utf-8") as f:
        json.dump(train_json, f, ensure_ascii=False, indent=None)


    test_df = pd.DataFrame(test_rows)[["user", "tool_name"]]
    test_df["tools"] = test_df["tool_name"].apply(lambda x: f"['{x}']")
    test_df = test_df[["user", "tools"]]
    test_df.to_excel(output_test_xlsx, index=False)



    # =================================================
    # 9. 训练集 / 测试集数量统计
    # =================================================
    print("\n【训练 / 测试集统计】")
    print(f"训练集样本数（json）：{len(train_json)}")
    print(f"测试集样本数（excel）：{len(test_df)}")
    print("\n【测试集按 tool 分布】")
    print(
        test_df["tools"]
        .value_counts()
        .sort_index()
        .to_string()
    )



# =====================================================
# 入口
# =====================================================
if __name__ == '__main__':
    data_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/所有垂域训练集.xlsx"

    configs = [
        (
            r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/新工具0109.xlsx",
            ["system_control"],
            {
                "domain_col": "domain",
                "tool_col": "tool_en_name",
                "dis_col": "description",
                "exclude_tools": ["not_supported","control_app"]
            }
        ),
        (
            r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/提醒垂域新工具api0112.xlsx",
            ["Sheet1"],
            {
                "domain_col": "domain",
                "tool_col": "tool_en_name",
                "dis_col": "tool_description",
                "exclude_tools": ["not_supported","control_app"]
            }
        )
    ]

    output_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/tool_embedding_data_ZH_NEW"
    test_ratio = 0.2

    tool_embedding_data_gen(data_path, configs, output_path, test_ratio)
