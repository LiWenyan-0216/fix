"""合并多个 Excel 文件到一个文件，每个源文件作为一个 sheet。"""
import os
import pandas as pd


def merge_excel(file_map: dict, output_path: str):
    """合并多个 Excel 到一个文件。

    Args:
        file_map: {sheet_name: file_path} 映射
        output_path: 输出 Excel 路径
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with pd.ExcelWriter(output_path) as writer:
        for sheet_name, file_path in file_map.items():
            # Excel sheet 名最长 31 字符
            safe_name = sheet_name[:31] if len(sheet_name) > 31 else sheet_name
            df = pd.read_excel(file_path)
            df.to_excel(writer, sheet_name=safe_name, index=False)
            print(f"  {safe_name}: {len(df)} 行 <- {os.path.basename(file_path)}")
    print(f"已保存: {output_path}")


if __name__ == "__main__":
    result_dir = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/result"
    output_path = os.path.join(result_dir, "8月新需求数据_合并.xlsx")

    file_map = {
        "vlm_llm_output_unused": os.path.join(result_dir, "vlm_llm_output_unused.xlsx"),
        "vlm_llm_output_rewrite": os.path.join(result_dir, "8月新需求数据vlm&llm_output_rewrite.xlsx"),
        "skill_output_unused": os.path.join(result_dir, "skill_output_unused.xlsx"),
        "skill_output_rewrite": os.path.join(result_dir, "8月新需求数据skill_output_rewrite.xlsx"),
    }

    merge_excel(file_map, output_path)
