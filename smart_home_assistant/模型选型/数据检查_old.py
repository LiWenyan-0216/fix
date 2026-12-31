import json
import pandas as pd


def check_label_vs_result_detailed(excel_path, output_path=None):
    """
    详细检查 entity_str (label) 和 result 的关系，保留原始 Excel 的所有列

    Args:
        excel_path: Excel 文件路径
        output_path: 输出结果 Excel 路径（可选）

    Returns:
        results_df: 包含原始数据和检查结果的 DataFrame
    """

    def parse_entity_str(entity_str):
        """解析 entity_str，提取工具信息"""
        if pd.isna(entity_str) or not isinstance(entity_str, str) or not entity_str.strip():
            return []
        try:
            entities = json.loads(entity_str)
            tools = []
            for item in entities:
                entity_id = item.get("entityId", "")
                domain = item.get("domain", "")
                service = item.get("service", "")
                service_data = item.get("service_data", None)
                # service_data 可能是 None、空字典、或有内容
                tools.append({
                    "entityId": entity_id,
                    "domain": domain,
                    "service": service,
                    "service_data": service_data if isinstance(service_data, dict) else {}
                })
            return tools
        except (json.JSONDecodeError, TypeError, ValueError):
            return []

    def parse_result(result_str):
        """解析 result，提取工具信息"""
        if pd.isna(result_str) or not isinstance(result_str, str) or not result_str.strip():
            return []
        try:
            results = json.loads(result_str)
            tools = []
            for item in results:
                func = item.get("function", {})
                name = func.get("name", "")
                arguments_str = func.get("arguments", "{}")
                try:
                    arguments = json.loads(arguments_str)
                except (json.JSONDecodeError, TypeError, ValueError):
                    arguments = {}

                # 从 arguments 中提取 service 和 service_data
                # arguments 格式: {"turn_on_service": {"service": "turn_on", "service_data": {...}}}
                service = ""
                service_data = {}
                for key, value in arguments.items():
                    if isinstance(value, dict):
                        service = value.get("service", key)
                        sd = value.get("service_data", None)
                        service_data = sd if isinstance(sd, dict) else {}
                        break

                tools.append({
                    "name": name,
                    "service": service,
                    "service_data": service_data
                })
            return tools
        except (json.JSONDecodeError, TypeError, ValueError):
            return []

    def normalize_value(val):
        """标准化值用于比较"""
        if val is None:
            return None
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            try:
                return float(val)
            except (ValueError, TypeError):
                return val
        if isinstance(val, str):
            try:
                return float(val)
            except ValueError:
                return val.lower().strip()
        return val

    def compare_service_data_detail(label_data, result_data):
        """详细比较两个参数字典，处理 None/空字典的情况"""
        label_dict = label_data if isinstance(label_data, dict) else {}
        result_dict = result_data if isinstance(result_data, dict) else {}

        label_keys = set(label_dict.keys())
        result_keys = set(result_dict.keys())

        extra_keys = result_keys - label_keys
        missing_keys = label_keys - result_keys
        common_keys = label_keys & result_keys

        value_diffs = []
        exact_matches = []
        for k in sorted(common_keys):
            label_val = normalize_value(label_dict[k])
            result_val = normalize_value(result_dict[k])

            if label_val == result_val:
                exact_matches.append(k)
            else:
                try:
                    if abs(float(label_val) - float(result_val)) < 1e-6:
                        exact_matches.append(k)
                    else:
                        value_diffs.append({
                            "参数名": k,
                            "label值": label_dict[k],
                            "result值": result_dict[k]
                        })
                except (ValueError, TypeError):
                    value_diffs.append({
                        "参数名": k,
                        "label值": label_dict[k],
                        "result值": result_dict[k]
                    })

        return {
            "多出参数": sorted(extra_keys),
            "缺少参数": sorted(missing_keys),
            "值不匹配": value_diffs,
            "完全匹配参数": sorted(exact_matches)
        }

    def compare_tools_detail(label_tools, result_tools):
        """详细比较 label 和 result 中的工具"""
        label_dict = {}
        for t in label_tools:
            key = f"{t['entityId']}/{t['service']}"
            label_dict[key] = t

        result_dict = {}
        for t in result_tools:
            key = f"{t['name']}/{t['service']}"
            result_dict[key] = t

        label_keys = set(label_dict.keys())
        result_keys = set(result_dict.keys())

        extra_tools = result_keys - label_keys
        missing_tools = label_keys - result_keys
        correct_tool_keys = label_keys & result_keys

        tool_param_details = []
        for key in sorted(correct_tool_keys):
            label_data = label_dict[key].get('service_data', {})
            result_data = result_dict[key].get('service_data', {})
            param_detail = compare_service_data_detail(label_data, result_data)
            param_detail["工具"] = key
            tool_param_details.append(param_detail)

        return extra_tools, missing_tools, tool_param_details

    # 读取 Excel（保留所有原始列）
    df = pd.read_excel(excel_path)

    # 存储检查结果的列表
    check_results = []

    for idx, row in df.iterrows():
        entity_str = row.get('entity_str', '')
        result_str = row.get('result', '')

        label_tools = parse_entity_str(entity_str)
        result_tools = parse_result(result_str)

        extra_tools, missing_tools, tool_param_details = compare_tools_detail(label_tools, result_tools)

        fully_correct_tools = [t for t in tool_param_details if
                               not t["多出参数"] and not t["缺少参数"] and not t["值不匹配"]]
        partial_correct_tools = [t for t in tool_param_details if
                                 not (not t["多出参数"] and not t["缺少参数"] and not t["值不匹配"])]

        # 判断状态
        if len(label_tools) == 0 and len(result_tools) == 0:
            status = "都为空"
        elif not extra_tools and not missing_tools and not tool_param_details:
            status = "完全正确"
        elif not extra_tools and not missing_tools:
            has_issue = any(t["多出参数"] or t["缺少参数"] or t["值不匹配"] for t in tool_param_details)
            status = "工具正确_参数有问题" if has_issue else "完全正确"
        else:
            status = "有问题"

        check_entry = {
            "label工具数": len(label_tools),
            "result工具数": len(result_tools),
            "多出工具": sorted(extra_tools),
            "缺少工具": sorted(missing_tools),
            "多出工具数": len(extra_tools),
            "缺少工具数": len(missing_tools),
            "参数待检查工具数": len(tool_param_details),
            "参数完全正确工具数": len(fully_correct_tools),
            "参数有问题工具数": len(partial_correct_tools),
            "参数详情": tool_param_details,
            "状态": status
        }
        check_results.append(check_entry)

    # 将检查结果添加到原始 DataFrame
    for key in check_results[0].keys():
        df[f"检查_{key}"] = [r[key] for r in check_results]

    # 统计汇总
    total = len(check_results)
    status_counts = {}
    for r in check_results:
        s = r["状态"]
        status_counts[s] = status_counts.get(s, 0) + 1

    print("=" * 60)
    print("检查结果汇总")
    print("=" * 60)
    print(f"总行数: {total}")
    for status, count in sorted(status_counts.items()):
        print(f"  {status}: {count}")

    # 详细输出有问题的行
    print("\n" + "=" * 60)
    print("逐行详情（只显示有问题的行）")
    print("=" * 60)

    for idx, r in enumerate(check_results):
        if r["状态"] in ["完全正确", "都为空"]:
            continue

        print(f"\n--- 行 {idx} | 状态: {r['状态']} ---")
        print(f"  Label工具数: {r['label工具数']}, Result工具数: {r['result工具数']}")

        if r["多出工具"]:
            print(f"  多出工具 ({r['多出工具数']}): {r['多出工具']}")
        if r["缺少工具"]:
            print(f"  缺少工具 ({r['缺少工具数']}): {r['缺少工具']}")

        for detail in r["参数详情"]:
            if detail["多出参数"] or detail["缺少参数"] or detail["值不匹配"]:
                print(f"  工具 '{detail['工具']}' 参数问题:")
                if detail["多出参数"]:
                    print(f"    多出参数: {detail['多出参数']}")
                if detail["缺少参数"]:
                    print(f"    缺少参数: {detail['缺少参数']}")
                if detail["值不匹配"]:
                    print(f"    值不匹配:")
                    for d in detail["值不匹配"]:
                        print(f"      {d['参数名']}: label={d['label值']}, result={d['result值']}")

    # 保存结果到 Excel
    if output_path:
        # 将列表/字典列转为字符串以便保存
        df_to_save = df.copy()
        list_cols = ["检查_多出工具", "检查_缺少工具"]
        for col in list_cols:
            df_to_save[col] = df_to_save[col].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
        df_to_save["检查_参数详情"] = df_to_save["检查_参数详情"].apply(
            lambda x: json.dumps(x, ensure_ascii=False)
        )

        df_to_save.to_excel(output_path, index=False)
        print(f"\n结果已保存到: {output_path}")

    return df


if __name__ == "__main__":
    check_label_vs_result_detailed(
        r"/opt/nas/p/liwenyan/0_HA_测试_260717/result/HA_简单意图_260717_10工具结果.xlsx",
        r"/opt/nas/p/liwenyan/0_HA_测试_260717/result/HA_简单意图_260717_10工具结果_检查.xlsx"
    )
