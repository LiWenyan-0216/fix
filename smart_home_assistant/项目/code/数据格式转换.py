# -*- coding: utf-8 -*-
"""
数据格式转换工具
将 assistant 的 content 内容包裹上 <tool_call> </tool_call> 标签
"""

import json
import os


def wrap_assistant_content_with_tool_call(input_path, output_path=None):
    """
    读取 JSONL 文件，将 assistant 消息的 content 用 <tool_call> </tool_call> 标签包裹

    Args:
        input_path: 输入 JSONL 文件路径
        output_path: 输出 JSONL 文件路径（可选，默认为 input_path 加 _tool_call 后缀）
    """
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_tool_call{ext}"

    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")

    line_count = 0
    modified_count = 0

    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue

            line_count += 1
            data = json.loads(line)

            messages = data.get("messages", [])

            for msg in messages:
                if msg.get("role") == "assistant":
                    content = msg.get("content", "")
                    start_marker = chr(60) + 'tool_call' + chr(62)
                    end_marker = chr(60) + '/' + 'tool_call' + chr(62)
                    if content and not content.strip().startswith(start_marker):
                        msg["content"] = f"{start_marker}\n{content}\n{end_marker}"
                        modified_count += 1

            json.dump(data, fout, ensure_ascii=False)
            fout.write('\n')

    print(f"处理完成: 共 {line_count} 行，修改 {modified_count} 行")
    return output_path


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python 数据格式转换.py <input.jsonl> [output.jsonl]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None

    wrap_assistant_content_with_tool_call(input_path, output_path)
