import ast
import json
import os
import random
import re
import time
from datetime import datetime
import pandas as pd
import requests
from openpyxl import Workbook, load_workbook
from prompts import expand_system_prompt_v2, rewrite_system_prompt_v2, check_system_prompt_v2


def post_deepseek(system_prompt, query_prompt, service_id, url_suffix="agent/stream/query"):
    url = "http://intelligent-dev-open.test.hihonor.com/aicloud/dispatcher/inquiry/v1/" + url_suffix
    # /aicloud/dispatcher/inquiry/v1/agent/stream/query 智能体查询接口
    # /aicloud/dispatcher/inquiry/v1/vlm/stream/query 大模型查询接口
    # /aicloud/dispatcher/inquiry/v1/vlm/content/stream/process 大模型内容处理接口
    # /aicloud/dispatcher/inquiry/v1/vlm/command/execute 大模型命令执行接口
    # /aicloud/dispatcher/inquiry/v1/vlm/file/upload 文件上传接口
    payload = json.dumps({
        "requestId": "66e1034a-b3ba-46d2-1232",
        "messages": [
            {"role": "system", "content": system_prompt},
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
    response = requests.request("POST", url, headers=headers, data=payload)
    end = time.time()
    rt_val = ''
    # print(response.content.decode("utf-8"))
    for i in response.iter_lines():
        utf_str = i.decode('utf-8', errors='ignore')
        # utf_str = i
        if re.findall(r'"body":\{"text":"(.*?)"\}', utf_str):
            # print(re.findall(r'"body":\{"text":"(.*?)"\}', utf_str ))
            rt_val += re.findall(r'"body":\{"text":"(.*?)"\}', utf_str)[0]
    rt_val = rt_val.replace('\\n', '\n')
    rt_val = rt_val.replace('\\', '')
    # print('****************post_deepseek****************')
    # print(rt_val)
    # print(f"时延：{end - start}")
    # print('****************post_deepseek****************')
    return rt_val, response.content.decode("utf-8"), end - start, response.status_code


def expand_and_rewrite_data(
        tool_api_path, save_path, expand_system_prompt, service_id, url_suffix,
        rewrite_system_prompt="", refresh_count=1, test_ratio=0.2, test_rewrite_ratio=0.5, train_rewrite_ratio=0.3,
        seed=42, num_negatives=10, check_system_prompt="", confusion_excel_path=None, tran_tool_api_path=None
):
    if not (0 <= test_ratio <= 1):
        print("必须 0 <= test_ratio <= 1")
        return False
    if not (0 <= train_rewrite_ratio <= 1):
        print("必须 0 <= train_rewrite_ratio <= 1")
        return False
    if not (0 <= test_rewrite_ratio <= 1):
        print("必须 0 <= test_rewrite_ratio <= 1")
        return False
    os.makedirs(save_path, exist_ok=True)
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    expand_output_xlsx = os.path.join(save_path, f"1_扩展且重写数据集_{time_str}.xlsx")
    all_df_with_all_check_xlsx = os.path.join(save_path, f"2_1_检查后全量数据集_{time_str}.xlsx")
    all_df_with_right_check_xlsx = os.path.join(save_path, f"2_2_检查后正确数据集_{time_str}.xlsx")
    pre_train_xlsx = os.path.join(save_path, f"3_1_分割后训练集_{time_str}.xlsx")
    pre_test_xlsx = os.path.join(save_path, f"3_2_分割后测试集_{time_str}.xlsx")
    train_pos_neg_tools_xlsx = os.path.join(save_path, f"4_分割后训练集获取正负例结果_{time_str}.xlsx")
    train_jsonl = os.path.join(save_path, f"5_train_{time_str}.jsonl")
    test_xlsx = os.path.join(save_path, f"5_test_{time_str}.xlsx")

    # ✅ 如果文件不存在，先创建并写表头
    if not os.path.exists(expand_output_xlsx):
        wb = Workbook()
        ws = wb.active
        ws.title = "data"
        ws.append(
            ["domain", "tool_name", "description", "user", "scene", "params", "tool_json", "is_written", "before_user"])
        wb.save(expand_output_xlsx)

    # 逐行读取 jsonl
    with open(tool_api_path, "r", encoding="utf-8") as f:
        for line in f:
            # 重复刷新多次，然后生成更多的语料
            if not line.strip():
                continue
            tool = json.loads(line)
            tool = strip_strings(tool)
            domain = tool.get("domain", "")
            name = tool.get("name", "")
            description = tool.get("description", "")
            query_prompt = f"工具JSON: {tool}"
            for i in range(refresh_count):
                rt_val, _, _, _ = post_deepseek(expand_system_prompt, query_prompt, service_id, url_suffix)
                rt_val = re.sub(r"^```(?:json)?\s*|\s*```$", "", rt_val.strip())
                print("模型返回：", rt_val)
                try:
                    result = json.loads(rt_val)
                except Exception as e:
                    print("JSON 解析失败，跳过：", e)
                    continue
                # ✅ for 循环出来一条 user，就立刻写一条
                for item in result:
                    user_query = item.get("query", "")
                    if not user_query:
                        continue
                    try:
                        coverage = item.get("coverage", {})
                        try:
                            scene = coverage.get("description_scene", "")
                        except Exception as e:
                            scene = None
                        try:
                            params = json.dumps(coverage.get("params", {}), ensure_ascii=False)
                        except Exception as e:
                            params = None
                    except Exception as e:
                        coverage = None
                        scene = None
                        params = None
                    wb = load_workbook(expand_output_xlsx)
                    ws = wb.active
                    ws.append([domain, name, description, user_query, scene, params, str(tool), "False", ""])
                    wb.save(expand_output_xlsx)
                    print("✅ 已写入：", user_query)
    # =================================================
    # ✅ 2. 基于生成的 全量Excel 进行按比例改写的拆分
    # =================================================
    # 1️⃣ 读取全量 expand 数据
    expand_df = pd.read_excel(expand_output_xlsx)
    print(f"✅ 初始生成条数: {len(expand_df)}")
    if expand_df.empty:
        print("没有生成扩展数据！！！！！！！！！！！！！！！！！")
        return
    rewrite_df = split_rewrite(expand_df, test_ratio, train_rewrite_ratio, test_rewrite_ratio, seed)
    print(f"✅ 需要重写条数: {len(rewrite_df)}")
    # =================================================
    # ✅ 3. 基于生成的 rewrite_df 正式改写
    # =================================================
    rewritten_df = rewrite_df_by_row(rewrite_df, rewrite_system_prompt, service_id, url_suffix)
    print(f"✅ 重写完毕条数: {len(rewritten_df)}")
    # =================================================
    # ✅ 4. 合并全量数据、rewritten_df
    # =================================================
    all_df = pd.concat([expand_df, rewritten_df], ignore_index=True)
    print(f"✅ 合并后条数: {len(all_df)}")
    # =================================================
    # ✅ 5. 去重 all_df 的 user 列，只保留第一条
    # =================================================
    all_df = all_df.drop_duplicates(subset=["user"], keep="first").reset_index(drop=True)
    print(f"✅ 去重后条数: {len(all_df)}")
    # =================================================
    # ✅ 6. check_train_test_data 检查是否满足原本工具定义JSON，返回两个df，一个和all_df数量一致多一列check_result=True/False，一个只保留check_result=True
    # =================================================
    all_df_with_all_check, all_df_with_right_check = check_train_test_data(check_system_prompt, all_df, service_id,
                                                                           url_suffix)
    all_df_with_all_check.to_excel(all_df_with_all_check_xlsx, index=False)
    all_df_with_right_check.to_excel(all_df_with_right_check_xlsx, index=False)
    print("✅ check 统计：")
    print(f"  - all_df_with_all_check: {len(all_df_with_all_check)}")
    print(f"  - all_df_with_right_check: {len(all_df_with_right_check)}")
    print(f"  - 保存路径:")
    print(f"    * {all_df_with_all_check_xlsx}")
    print(f"    * {all_df_with_right_check_xlsx}")
    # =================================================
    # ✅ 7. all_df_with_right_check 分割 train/test
    # =================================================
    train_df, test_df = split_train_test(all_df_with_right_check, test_ratio, seed)
    print("✅ train / test 切分结果：")
    print(f"  - train: {len(train_df)}")
    print(f"  - test : {len(test_df)}")
    print(f"  - test 占比: {len(test_df) / (len(train_df) + len(test_df)):.2%}")
    print("✅ train 工具数:", train_df["tool_name"].nunique())
    print("✅ test  工具数:", test_df["tool_name"].nunique())
    train_df.to_excel(pre_train_xlsx, index=False)
    test_df.to_excel(pre_test_xlsx, index=False)
    # =================================================
    # ✅ 8. 训练集获取 positive_tools 和 negative_tools
    # =================================================
    train_pos_neg_tools_df = build_positive_negative_tools(train_df, tran_tool_api_path, confusion_excel_path,
                                                           total_negative_num=num_negatives)
    train_pos_neg_tools_df.to_excel(train_pos_neg_tools_xlsx, index=False)
    generate_jsonl_from_excel(train_pos_neg_tools_xlsx, tran_tool_api_path, train_jsonl)
    build_test_xlsx(test_df, test_xlsx)


def split_train_test(df, test_ratio, seed):
    rng = random.Random(seed)

    train_rows = []
    test_rows = []

    # =================================================
    # Step 1：按 domain + tool_name 分桶切分
    # =================================================
    for (domain, tool), group in df.groupby(["domain", "tool_name"]):
        rows = group.to_dict("records")
        rng.shuffle(rows)

        n = len(rows)

        # ✅ 如果 tool 下数据太少，全部进 train
        if n <= 1:
            train_rows.extend(rows)
            continue

        # ✅ 至少 2 条，test 至少 1 条
        test_n = max(1, int(round(n * test_ratio)))

        test_rows.extend(rows[:test_n])
        train_rows.extend(rows[test_n:])

    train_df = pd.DataFrame(train_rows)
    test_df = pd.DataFrame(test_rows)

    return train_df, test_df


def split_rewrite(expand_df, test_ratio, train_rewrite_ratio, test_rewrite_ratio, seed=42):
    rng = random.Random(seed)
    df = expand_df

    if df.empty:
        return pd.DataFrame(columns=df.columns)

    # ✅ 1️⃣ 计算全局 rewrite 比例
    total_ratio = (test_ratio * test_rewrite_ratio + (1 - test_ratio) * train_rewrite_ratio)
    total_ratio = min(max(total_ratio, 0.0), 1.0)

    if total_ratio <= 0:
        return pd.DataFrame(columns=df.columns)

    total_n = int(round(len(df) * total_ratio))
    total_n = max(total_n, 1)

    selected_indices = set()

    # ✅ 2️⃣ 每个 tool 至少抽 1 条
    grouped = df.groupby("tool_name")

    for _, group in grouped:
        idx = group.sample(
            n=1,
            random_state=rng.randint(0, 10 ** 9)
        ).index[0]
        selected_indices.add(idx)

    # ✅ 3️⃣ 如果已经超过 total_n，直接返回
    if len(selected_indices) >= total_n:
        return df.loc[list(selected_indices)].reset_index(drop=True)

    # ✅ 4️⃣ 从剩余样本中随机补齐
    remaining_indices = list(set(df.index) - selected_indices)
    rng.shuffle(remaining_indices)

    need_n = total_n - len(selected_indices)
    selected_indices.update(remaining_indices[:need_n])

    rewrite_df = df.loc[list(selected_indices)].reset_index(drop=True)
    return rewrite_df


def rewrite_df_by_row(need_rewrite_df, rewrite_system_prompt, service_id, url_suffix):
    rewritten_rows = []

    for idx, row in need_rewrite_df.iterrows():
        raw_user_query = row["user"]
        model_input = f"""用户Query：{raw_user_query}\n工具JSON：{row["tool_json"]}"""

        # === 调模型：一条一条 rewrite（符合你当前节奏） ===
        rt_val, _, _, _ = post_deepseek(rewrite_system_prompt, model_input, service_id, url_suffix)
        rt_val = re.sub(r"^```(?:json)?\s*|\s*```$", "", rt_val.strip())

        new_query = raw_user_query

        if rt_val:
            try:
                rewrite_obj = json.loads(rt_val)
                rewritten = rewrite_obj.get("rewritten", "")
                if rewritten:
                    new_query = rewritten
            except Exception:
                pass

        new_row = dict(row)
        new_row["before_user"] = raw_user_query
        new_row["user"] = new_query
        new_row["is_written"] = "True"

        rewritten_rows.append(new_row)

        print(f"✏️ rewrite 完成 [{idx}]: {raw_user_query} -> {new_query}")

    return pd.DataFrame(rewritten_rows)


def build_test_xlsx(final_test_df, output_test_xlsx):
    rows = []

    for _, r in final_test_df.iterrows():
        user = r.get("user", "")
        tool_name = r.get("tool_name", "")

        if not user or not tool_name:
            continue

        rows.append({
            "user": user,
            "tools": [tool_name]
        })

    test_df = pd.DataFrame(rows)
    test_df.to_excel(output_test_xlsx, index=False)

    print(f"✅ 测试集 Excel 已生成: {output_test_xlsx}")
    print(f"✅ 样本数: {len(test_df)}")


def check_train_test_data(check_system_prompt, all_df, service_id, url_suffix):
    """
    检查 user 是否满足 tool_json 定义
    返回：
    - checked_all_df：与 all_df 行数一致，多一列 check_result ("True"/"False")
    - checked_right_df：仅保留 check_result == "True"
    """
    df = all_df.copy()
    if "user" not in df.columns or "tool_json" not in df.columns:
        raise ValueError("all_df 中必须包含 user 和 tool_json 两列")
    check_results = []
    for idx, row in df.iterrows():
        user = str(row["user"]).strip()
        tool_json = str(row["tool_json"]).strip()
        if not user or not tool_json:
            check_results.append("False")
            continue
        check_system_prompt_replace = check_system_prompt.replace(
            "$${TOOL_JSON}$$", tool_json
        )
        query_prompt = f"用户Query: {user}"
        try:
            rt_val, _, _, _ = post_deepseek(check_system_prompt_replace, query_prompt, service_id, url_suffix)
            rt_val = re.sub(r"^```(?:json)?\s*|\s*```$", "", rt_val.strip())
            result = json.loads(rt_val)
            check_result = result.get("check_result", "False")
            if check_result not in ("True", "False"):
                check_result = "False"
        except Exception as e:
            print(f"❌ 第 {idx} 行检查失败：{e}")
            check_result = "False"
        check_results.append(check_result)
    # ✅ 写回结果列（行数不变）
    df["check_result"] = check_results
    # ✅ 仅保留 True
    df_right = df[df["check_result"] == "True"].reset_index(drop=True)
    return df, df_right


def build_positive_negative_tools(
        df: pd.DataFrame, tool_api_path: str, confusion_excel_path: str,
        total_negative_num: int = 10, confusion_pick_num: int = 5,
):
    """
    为 df 中每一行生成 positive_tools 和 negative_tools，并导出 Excel
    """
    # ===== 1. 读取 tool_api.jsonl，获取所有工具名 =====
    df = strip_df_strings(df)
    all_tools = []
    with open(tool_api_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            item = strip_strings(item)
            if "name" in item:
                all_tools.append(item["name"])
    all_tools = list(set(all_tools))  # 去重
    # ===== 2. 读取混淆工具表 =====
    confusion_df = pd.read_excel(confusion_excel_path)
    confusion_df = strip_df_strings(confusion_df)
    confusion_map = {}
    for _, row in confusion_df.iterrows():
        tool = str(row["tool"]).strip()
        similar_tools = ast.literal_eval(row["similar_tools"])
        confusion_map[tool] = [t.strip() for t in similar_tools]
    result_rows = []
    # ===== 3. 遍历 df =====
    for idx, row in df.iterrows():
        dialog_id = idx + 1
        domain = row["domain"]
        user = row["user"]
        tool_name = str(row["tool_name"]).strip()
        # ===== positive_tools =====
        positive_tools = [tool_name]
        # ===== negative_tools =====
        negative_tools = []
        # 3.1 从混淆工具中取
        if tool_name in confusion_map:
            candidates = [t for t in confusion_map[tool_name] if t != tool_name]
            picked_confusion = random.sample(candidates, min(confusion_pick_num, len(candidates)))
            negative_tools.extend(picked_confusion)
        # 3.2 从 tool_api 中补齐
        remaining_num = total_negative_num - len(negative_tools)
        tool_api_candidates = [
            t for t in all_tools
            if t not in positive_tools
               and t not in negative_tools
        ]
        if len(tool_api_candidates) < remaining_num:
            raise ValueError(
                f"Row {idx}: insufficient tool_api candidates, "
                f"need={remaining_num}, got={len(tool_api_candidates)}"
            )
        picked_from_api = random.sample(tool_api_candidates, remaining_num)
        negative_tools.extend(picked_from_api)
        # 最终校验
        if len(negative_tools) != total_negative_num:
            raise ValueError(
                f"Row {idx}: negative_tools size mismatch, "
                f"expected={total_negative_num}, got={len(negative_tools)}"
            )
        result_rows.append({
            "dialog_id": dialog_id,
            "domain": domain,
            "user": user,
            "positive_tools": positive_tools,
            "negative_tools": negative_tools,
        })
    # ===== 4. 导出 =====
    result_df = pd.DataFrame(result_rows)
    return result_df


def generate_jsonl_from_excel(input_excel_path, tool_api_path, output_jsonl_path, sheet_name=None):
    """
    根据给定的Excel文件和工具API描述文件，生成JSONL格式的训练数据。
    此版本包含强校验，任何错误或格式不匹配将抛出异常。
    Args:
        input_excel_path (str): 包含 'user', 'positive_tools', 'negative_tools' 列的Excel文件路径。
        tool_api_path (str): 包含工具定义信息的 jsonl 文件路径。
        output_jsonl_path (str): 生成的JSONL文件的保存路径。
    """
    # 1. 读取主Excel文件
    try:
        if sheet_name:
            df_data = pd.read_excel(input_excel_path, sheet_name=sheet_name)
        else:
            df_data = pd.read_excel(input_excel_path)
        df_data = strip_df_strings(df_data)
    except FileNotFoundError:
        raise FileNotFoundError(f"错误：输入Excel文件未找到：{input_excel_path}")
    except Exception as e:
        raise Exception(f"读取输入Excel文件时发生错误：{e}")
    # 2. 读取工具API jsonl 文件并创建描述映射
    try:
        tool_descriptions = {}
        with open(tool_api_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                item = strip_strings(item)
                if "name" not in item or "description" not in item:
                    raise ValueError(
                        f"错误：工具API jsonl 第 {line_num} 行缺少 'name' 或 'description' 字段。"
                    )
                tool_descriptions[str(item["name"]).strip()] = str(item["description"]).strip()
    except FileNotFoundError:
        raise FileNotFoundError(f"错误：工具API jsonl 文件未找到：{tool_api_path}")
    except Exception as e:
        raise Exception(f"读取工具API jsonl 文件时发生错误：{e}")
    # 用于存储所有JSONL行的列表
    jsonl_lines = []
    # 3. 遍历主DataFrame中的每一行，生成JSON对象
    for index, row in df_data.iterrows():
        user_query = str(row['user'])  # 确保用户Query是字符串
        # 处理正例工具
        positive_tools_str = row['positive_tools']
        positive_messages = []
        if pd.notna(positive_tools_str):
            if not isinstance(positive_tools_str, str):
                raise TypeError(
                    f"错误：行 {index} 的 'positive_tools' 列类型不正确，应为字符串，但实际是 {type(positive_tools_str)}")
            try:
                positive_tool_list = ast.literal_eval(positive_tools_str)
                if not isinstance(positive_tool_list, list):
                    raise ValueError(f"错误：行 {index} 的 'positive_tools' 列解析后不是列表格式：{positive_tools_str}")

                for positive_tools in positive_tool_list:
                    desc = tool_descriptions.get(str(positive_tools))
                    if desc:
                        positive_messages.append([{"role": "user", "content": desc}])
                    else:
                        raise ValueError(
                            f"错误：在行 {index} 的正例工具 '{positive_tools}' 未找到描述。请检查工具名称是否在API文件中。")
            except (ValueError, SyntaxError) as e:
                raise ValueError(
                    f"错误：无法解析行 {index} 的 'positive_tools' 列为列表：{positive_tools_str}。原始错误：{e}")
        # 处理负例工具
        negative_tools_str = row['negative_tools']
        negative_messages = []
        if pd.notna(negative_tools_str):
            if not isinstance(negative_tools_str, str):
                raise TypeError(
                    f"错误：行 {index} 的 'negative_tools' 列类型不正确，应为字符串，但实际是 {type(negative_tools_str)}")
            try:
                negative_tool_list = ast.literal_eval(negative_tools_str)
                if not isinstance(negative_tool_list, list):
                    raise ValueError(f"错误：行 {index} 的 'negative_tools' 列解析后不是列表格式：{negative_tools_str}")

                for positive_tools in negative_tool_list:
                    desc = tool_descriptions.get(str(positive_tools))
                    if desc:
                        negative_messages.append([{"role": "user", "content": desc}])
                    else:
                        raise ValueError(
                            f"错误：在行 {index} 的负例工具 '{positive_tools}' 未找到描述。请检查工具名称是否在API文件中。")
            except (ValueError, SyntaxError) as e:
                raise ValueError(
                    f"错误：无法解析行 {index} 的 'negative_tools' 列为列表：{negative_tools_str}。原始错误：{e}")
        # 构建最终的JSON结构
        json_entry = {
            "messages": [{"role": "user", "content": user_query}],
            "positive_messages": positive_messages,
            "negative_messages": negative_messages
        }
        jsonl_lines.append(json.dumps(json_entry, ensure_ascii=False))
    # 4. 将所有JSON对象写入JSONL文件
    try:
        with open(output_jsonl_path, 'w', encoding='utf-8') as f:
            for line in jsonl_lines:
                f.write(line + '\n')
        print(f"成功生成JSONL文件：{output_jsonl_path}")
    except Exception as e:
        raise Exception(f"写入JSONL文件时发生错误：{e}")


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


if __name__ == "__main__":
    tool_api_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260204/embedding_retrieval_api_v6_part3.jsonl"
    save_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260205/data_part3"
    url_suffix = "vlm/stream/query"
    service_id = "600308739fe641ab972ad6b5320d3fbb"
    refresh_count = 7
    num_negatives = 10
    test_ratio = 0.2
    test_rewrite_ratio = 0.5
    train_rewrite_ratio = 0.3
    seed = 42
    expand_system_prompt = expand_system_prompt_v2
    rewrite_system_prompt = rewrite_system_prompt_v2
    check_system_prompt = check_system_prompt_v2
    confusion_excel_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260204/top_5混淆工具.xlsx"
    tran_tool_api_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260204/embedding_retrieval_api_v6.jsonl"
    expand_and_rewrite_data(
        tool_api_path=tool_api_path,
        save_path=save_path,
        expand_system_prompt=expand_system_prompt,
        service_id=service_id,
        url_suffix=url_suffix,
        rewrite_system_prompt=rewrite_system_prompt,
        refresh_count=refresh_count,
        test_ratio=test_ratio,
        test_rewrite_ratio=test_rewrite_ratio,
        train_rewrite_ratio=train_rewrite_ratio,
        seed=seed,
        num_negatives=num_negatives,
        check_system_prompt=check_system_prompt,
        confusion_excel_path=confusion_excel_path,
        tran_tool_api_path=tran_tool_api_path
    )
