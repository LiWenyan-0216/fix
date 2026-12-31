import argparse
import json
import os
import time
import re
import pandas as pd
import sglang as sgl


def parse_tool_calls(text: str) -> tuple[list, list, list]:
    # 确切的编排结果列表 非模糊带有参数和参数值的编排结果 不包括模糊 和 not_support
    tool_calls = []
    # 候选工具列表 包括 not_support 模糊候选tool 非模糊带有参数和参数值的tool
    tools = []
    # 可能的提示
    parse_tips = []
    # 先提取 <tool_call>...</tool_call> 块
    tc_pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
    tc_matches = re.findall(tc_pattern, text, re.DOTALL)
    for idx,tc_content in enumerate(tc_matches):
        # ── 格式 2: Qwen3.6 原生 <function=xxx> 标签 ──
        tc_content_strip = tc_content.strip()
        # 判断开头有没有 Ambiguous 标识
        is_ambiguous = re.match(r"^\s*Ambiguous\b", tc_content_strip)
        if is_ambiguous:
            parse_tips.append(f"第{idx+1}个 <tool_call> 块中存在 Ambiguous 标识, 疑似模糊Query")
        # 提取所有 <function=...>...</function>
        func_pattern = r"<function\s*=\s*(\S+?)>(.*?)</function>"
        func_matches = re.findall(func_pattern, tc_content, re.DOTALL)
        for func_idx, (func_name, func_body) in enumerate(func_matches):
            func_name_strip = func_name.strip()
            func_body_strip = func_body.strip()
            if func_name_strip not in tools:
                tools.append(func_name_strip)
            # 有服务名：<parameter=服务名>...</parameter>（普通，非模糊）
            param_pattern = r"<parameter(?:\s*=\s*([^\s>]+))?>\s*(.*?)\s*</parameter>"
            named_params = re.findall(param_pattern, func_body_strip, re.DOTALL)
            if len(named_params) == 0:
                # 没有匹配到参数记录
                if func_name_strip == "not_support":
                    parse_tips.append(f"第{idx+1}个 <tool_call> 块的 第{func_idx+1}个 <function> 中没有匹配到参数记录, 当前 function 为 {func_name_strip}, 疑似不支持Query")
                else:
                    parse_tips.append(f"第{idx+1}个 <tool_call> 块的 第{func_idx+1}个 <function> 中没有匹配到参数记录, 当前 function 为 {func_name_strip}, 非not_support, 疑似模糊Query")
            else:
                # 说明匹配到多个参数记录, 这是不合理结构 一个 <function>块里面应该只有一个 <parameter> 块,这里应该只取第一个块
                if len(named_params) > 1:
                    parse_tips.append(f"第{idx+1}个 <tool_call> 块的 第{func_idx+1}个 <function> 中匹配到多个参数记录, 这里只获取第一个参数块")
                service_name, param_val = named_params[0]
                service_name_strip = service_name.strip()
                param_val_strip = param_val.strip()
                if not service_name_strip:
                    if func_name_strip == "not_support":
                        parse_tips.append(f"第{idx+1}个 <tool_call> 块的 第{func_idx+1}个 <function> 中没有服务名, 当前 function 为 {func_name_strip}, 疑似不支持Query")
                    else:
                        parse_tips.append(f"第{idx+1}个 <tool_call> 块的 第{func_idx+1}个 <function> 中没有服务名, 当前 function 为 {func_name_strip}, 非not_support, 疑似模糊Query")
                else:
                    if func_name_strip == "not_support":
                        parse_tips.append(f"第{idx+1}个 <tool_call> 块的 第{func_idx+1}个 <function> 中有服务名, 当前 function 为 {func_name_strip}, 疑似模糊Query,不应有 服务 和 参数")
                    else:
                        try:
                            arguments = json.loads(param_val_strip)
                        except json.JSONDecodeError:
                            arguments = param_val_strip
                            if not arguments:
                                arguments = {}
                        tool_calls.append({"name": func_name_strip, "arguments": {service_name_strip: arguments}})
    return tool_calls, tools, parse_tips


def batch_inference(prepared_file, model_path, output_dir, tag, *, tp_size=2, dp_size=4):
    # 加载 JSON 数据
    with open(prepared_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    test_data = data
    infer_tasks = []
    for idx, item in enumerate(data):
        prompt_string = item.get("prompt_string")
        if prompt_string:
            infer_tasks.append((idx, prompt_string))

    input_prompts = [task[1] for task in infer_tasks]
    llm = sgl.Engine(
        model_path=model_path,
        context_length=30000,
        tp_size=tp_size,
        dp_size=dp_size,
        cuda_graph_max_bs=16,
        attention_backend="flashinfer",
        mem_fraction_static=0.8,
    )
    sampling_params = {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_new_tokens": 4096,
    }
    t1 = time.time()
    print("start generate!")
    print("推理样本数量：", len(input_prompts))
    if input_prompts:
        print("示例请求：", input_prompts[0][:500], "...")
    outputs = llm.generate(input_prompts, sampling_params)
    t2 = time.time()
    print("used time:", t2 - t1)

    save_rows = []
    for ind, output in enumerate(outputs):
        gen_text = output["text"]
        tool_calls, model_tools, parse_tips = parse_tool_calls(gen_text)
        idx, _ = infer_tasks[ind]
        item = test_data[idx]

        # 提取工具调用结果（格式与 model_client_transformers_35B-A3B_False.py 一致）
        tool_call_result = None
        status = False
        if tool_calls:
            formatted_tool_calls = [{"type": "function", "function": tc} for tc in tool_calls]
            tool_call_result = json.dumps(formatted_tool_calls, ensure_ascii=False)
            status = True

        # 构造输出行（与 model_client_transformers_35B-A3B_False.py 格式一致）
        save_rows.append({
            "dialog_id": item.get("dialog_id"),
            "user": item.get("messages", [{}])[1].get("content", "") if len(item.get("messages", [])) > 1 else "",
            "tools": item.get("tools"),
            "entity_str": item.get("entity_str"),
            "all_tools": json.dumps(item.get("need_retrieval_tools", []), ensure_ascii=False),
            "result": tool_call_result,
            "status": status,
            "response_text": gen_text,
            "parse_tips": json.dumps(parse_tips, ensure_ascii=False),
            "model_tools": json.dumps(model_tools, ensure_ascii=False),
        })

    # 保存 Excel
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/{tag}.xlsx"
    save_df = pd.DataFrame(save_rows)
    save_df.to_excel(output_path, index=False)
    print(f"data count: {len(save_rows)}")
    print(f"saved to: {output_path}")


if __name__ == "__main__":
    prepared_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/测试集V4/测试集V4_service_data不为空_inference_False_20tools_P3.json"
    output_dir = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/inference_result"
    model_path = "/opt/nas/s/cloud-llm/lwy/0_smart_home_assistant/260813/smart_home_assistant_agent_V7_P3_260813/v1-20260813-151440/checkpoint-337"
    tag = "smart_home_assistant_agent_V7_P3_260813_337_service_data不为空_epoch3"
    devices = "0,1,2,3,4,5,6,7"

    parser = argparse.ArgumentParser(description="智能家居任务推理")
    parser.add_argument("--prepared_file", type=str, default=prepared_file, help="inference JSON")
    parser.add_argument("--output_dir", type=str, default=output_dir)
    parser.add_argument("--tag", type=str, default=tag)
    parser.add_argument("--MODEL_PATH", type=str, default=model_path)
    parser.add_argument("--DEVICES", type=str, default=devices)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.DEVICES
    tp_size = 2
    dp_size = max(1, len(args.DEVICES.split(",")) // 2)

    batch_inference(
        args.prepared_file,
        args.MODEL_PATH,
        args.output_dir,
        args.tag,
        tp_size=tp_size,
        dp_size=dp_size,
    )

"""
export CUDA_PATH=/opt/nas/s/clk/cuda-12.2
export PATH=$CUDA_PATH/bin:$PATH
export CUDNN_ROOT=/opt/nas/p/conda/envs/clk_verl_swift/lib/python3.12/site-packages/nvidia/cudnn
export CPLUS_INCLUDE_PATH=$CUDNN_ROOT/include:${CPLUS_INCLUDE_PATH:-}
export LIBRARY_PATH=$CUDNN_ROOT/lib:${LIBRARY_PATH:-}
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$CUDNN_ROOT/lib:$LD_LIBRARY_PATH
"""