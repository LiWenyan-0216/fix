import json
import pandas as pd


def parse_and_fix_entity_id(excel_path, output_path=None):
    """
    解析 Excel 文件中的 entity_json_human 列，修复缺少 '.' 的 entityId。

    规则：
    - 如果 entityId 中不包含 '.'，则将其修改为 domain.strip() + entityId.strip()
    - 否则保持原样

    Args:
        excel_path: 输入 Excel 文件路径
        output_path: 输出 Excel 文件路径（可选）

    Returns:
        处理后的 DataFrame
    """
    # 读取 Excel
    df = pd.read_excel(excel_path)

    if 'entity_json_human' not in df.columns:
        raise ValueError("Excel 中找不到 'entity_json_human' 列")

    def fix_entities(row_idx, entities_str):
        """修复单个行的 entities"""
        if pd.isna(entities_str) or not entities_str:
            return []

        try:
            entities = json.loads(entities_str)
        except (json.JSONDecodeError, TypeError):
            print(f"第 {row_idx} 行 JSON 解析失败: {entities_str}")
            return []

        fixed = []
        for item in entities:
            entity_id = item.get("entityId", "")
            domain = item.get("domain", "")

            # 如果 entityId 中没有 '.'，拼接 domain + entityId
            if '.' not in entity_id:
                entity_id = domain.strip() + entity_id.strip()
                item["entityId"] = entity_id

            fixed.append(item)

        return fixed

    # 处理每一行
    for idx, row in df.iterrows():
        entities_str = row.get('entity_json_human', '')
        fixed_entities = fix_entities(idx, entities_str)
        df.at[idx, 'entity_json_human_fixed'] = json.dumps(fixed_entities, ensure_ascii=False)

    # 保存结果
    if output_path:
        df.to_excel(output_path, index=False)
        print(f"已保存到: {output_path}")

    return df


if __name__ == "__main__":
    excel_path = r"D:\PythonCode\PhoneAgent\0_Skills\260717_工具定义生成\GPT工具编排结果_处理后.xlsx"
    output_path = r"D:\PythonCode\PhoneAgent\0_Skills\260717_工具定义生成\GPT工具编排结果_修复后.xlsx"

    df = parse_and_fix_entity_id(excel_path, output_path)

    # 打印前几行查看结果
    print("\n处理结果示例：")
    for idx, row in df.head(3).iterrows():
        print(f"\n第 {idx} 行:")
        fixed = json.loads(row['entity_json_human_fixed'])
        for item in fixed:
            print(f"  entityId: {item['entityId']}, domain: {item['domain']}")
