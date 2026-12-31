import argparse
import json
import os
import time
import re
import pandas as pd
import sglang as sgl


def parse_tool_calls(text: str) -> list[dict]:
    """
    解析 <tool_call>...</tool_call> 块，兼容两种格式：

    格式 1 (标准 JSON):
      <tool_call>{"name":"xxx", "arguments":{...}}</tool_call>

    格式 2 (Qwen3.6 原生标签):
      <tool_call>
      <function=fan.xxx>
      <parameter=turn_on_service>
      {"service":"turn_on","service_data":{...}}
      </parameter>
      </function>
      </tool_call>
    """
    tool_calls = []

    # 先提取 <tool_call>...</tool_call> 块
    tc_pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
    tc_matches = re.findall(tc_pattern, text, re.DOTALL)

    for tc_content in tc_matches:
        # ── 格式 2: Qwen3.6 原生 <function=xxx> 标签 ──
        func_pattern = r"<function\s*=\s*(\S+?)>"
        func_matches = re.findall(func_pattern, tc_content)
        if func_matches:
            func_name = func_matches[0]
            arguments = {}
            param_pattern = r"<parameter\s*=\s*(\S+?)>\s*(.*?)\s*</parameter>"
            param_matches = re.findall(param_pattern, tc_content, re.DOTALL)
            for param_name, param_val in param_matches:
                try:
                    arguments[param_name] = json.loads(param_val.strip())
                except json.JSONDecodeError:
                    arguments[param_name] = param_val.strip()
            tool_calls.append({"name": func_name, "arguments": arguments})
            continue

        # ── 格式 1: 标准 JSON ──
        try:
            tool_calls.append(json.loads(tc_content))
        except json.JSONDecodeError:
            try:
                import json5
                tool_calls.append(json5.loads(tc_content))
            except Exception:
                print(f"[WARN] 无法解析: {tc_content[:200]}")

    return tool_calls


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
        tool_calls = parse_tool_calls(gen_text)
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
        })

    # 保存 Excel
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/{tag}.xlsx"
    save_df = pd.DataFrame(save_rows)
    save_df.to_excel(output_path, index=False)
    print(f"data count: {len(save_rows)}")
    print(f"saved to: {output_path}")


if __name__ == "__main__":
    prepared_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260728/inference_data_False.json"
    output_dir = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260728/outputs"
    # model_path = "/opt/nas/s/cloud-llm/lwy/0_smart_home_assistant/260724/smart_home_assistant_agent_260724_V1/v4-20260724-171751/checkpoint-546-merged"
    # model_path = "/opt/nas/s/cloud-llm/lwy/0_smart_home_assistant/260724/smart_home_assistant_agent_260724_V1/v4-20260724-171751/checkpoint-546"
    model_path = "/opt/nas/s/cloud-llm/lwy/0_smart_home_assistant/260724/smart_home_assistant_agent_260724_V1/v4-20260724-171751/checkpoint-455"
    # tag = "smart_home_qwen3_5_260728_546"
    tag = "smart_home_qwen3_5_260728_455_未转换"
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