
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

###########################################
# 配置
###########################################

RERANK_MODEL_PATH = (
    "/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/"
    "lwy_20260206_ZH/Qwen3-Reranker-4B_lr6e-6_ep3_原负例混淆组合_包括多任务_V1_122302/"
    "v0-20260206-122335/checkpoint-1452"
)

# RERANK_MODEL_PATH = (
#     "/opt/nas/p/jcd/output_model/"
#     "jcd_20260204_rerank_4b/Qwen3-Reranker-4B_lr6e-6_ep5_0204_104646/"
#     "v0-20260204-104700/checkpoint-175"
# )


USE_GPU = True
GPU_ID = 0
# MAX_RERANK_LEN = 4096
MAX_RERANK_LEN = 2048

prefix_str = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
    "<|im_start|>user\n"
)
suffix_str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

###########################################
# 设备
###########################################

def get_device():
    if USE_GPU and torch.cuda.is_available():
        return torch.device(f"cuda:{GPU_ID}")
    return torch.device("cpu")

device = get_device()
print(f"使用设备: {device}")

###########################################
# 加载模型
###########################################

tokenizer = AutoTokenizer.from_pretrained(
    RERANK_MODEL_PATH,
    local_files_only=True,
    padding_side="left",
    fix_mistral_regex=True,
)

model = AutoModelForCausalLM.from_pretrained(
    RERANK_MODEL_PATH,
    local_files_only=True,
    torch_dtype=torch.float16,
)
model.to(device)
model.eval()

print("Reranker 模型加载完成")

###########################################
# Reranker 推理函数
###########################################

def format_pair(query, doc, instruction=None):
    if instruction is None:
        instruction = "Given a web search query, retrieve relevant passages that answer the query"
    return (
        f"<Instruct>: {instruction}\n"
        f"<Query>: {query}\n"
        f"<Document>: {doc}"
    )

def build_inputs(pairs):
    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix_str, add_special_tokens=False)
    # return_attention_mask=False,
    encoded = tokenizer(
        pairs,
        truncation="longest_first",
        max_length=MAX_RERANK_LEN - len(prefix_ids) - len(suffix_ids),
        padding=False,
        return_attention_mask=False,
    )
    for i, ids in enumerate(encoded["input_ids"]):
        encoded["input_ids"][i] = prefix_ids + ids + suffix_ids

    batch = tokenizer.pad(encoded, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}

@torch.no_grad()
def rerank_scores(query, documents):
    pairs = [format_pair(query, doc) for doc in documents]
    inputs = build_inputs(pairs)

    outputs = model(**inputs)
    logits = outputs.logits[:, -1, :]  # [B, V]

    yes_id = tokenizer.convert_tokens_to_ids("yes")
    no_id = tokenizer.convert_tokens_to_ids("no")

    yes_logits = logits[:, yes_id]
    no_logits = logits[:, no_id]

    scores = torch.stack([no_logits, yes_logits], dim=1)
    probs = F.softmax(scores, dim=1)[:, 1]  # p_yes

    return probs.cpu().tolist()

###########################################
# 样例测试
###########################################

if __name__ == "__main__":

    query = "开启省电模式"

    # documents = [
    #     "本工具支持对电量进行操作，支持设置、查询、打开或关闭电量相关功能。包括查询电量的使用情况，剩余电量的查询，使用模式的切换(性能模式:提升设备性能，增加电量使用;省电模式:关闭部分功能，减少电量消耗;超级省电模式:关闭大部分功能，极限省电。)。以及电量百分比显示在电池内或电池外。",
    #     "该工具提供对设备电源状态与屏幕状态的控制功能。支持设备的开机、关机、重启、待机、休眠、灭屏、亮屏、锁屏等基础操作，并可在需要时结合时间设置、二次确认或指定应用执行相关操作。",
    #     "该工具用于集中管理设备的显示与亮度设置，包括屏幕亮度调节、熄屏/休眠时间配置及相关策略控制。用户可根据环境光和使用习惯调整显示效果，以平衡视觉体验与能耗。同时，该工具支持功能开关、参数设置、状态查询。",
    #     "该工具提供对移动数据及流量管理相关功能的综合管理与控制功能。支持移动数据的开启与关闭、流量卡切换、流量使用情况查询、剩余流量与流量账单查看、流量套餐限额提醒设置、流量控制与排行查看、流量校准、省流量模式管理等操作，并支持结合指定应用执行相关操作。",
    #     "该工具提供对设备互动屏保功能(一种屏幕保护程序，它会在手机锁屏状态下显示动态效果，并且可以与用户进行互动。)进行管理与控制能力。该工具支持对互动屏保功能的开启与关闭、展示样式及交互规则的设置，以及当前状态的查询，并可结合指定应用对其在互动屏保中的内容或效果进行管理。",
    # ]

    documents = [
        "本工具支持对电量进行操作，支持设置、查询、打开或关闭电量相关功能。包括查询电量的使用情况，剩余电量的查询，使用模式的切换(性能模式:提升设备性能，增加电量使用;省电模式:关闭部分功能，减少电量消耗;超级省电模式:关闭大部分功能，极限省电。)。以及电量百分比显示在电池内或电池外。",
        "该工具提供对设备电源状态与屏幕状态的控制功能。支持设备的开机、关机、重启、待机、休眠、灭屏、亮屏、锁屏等基础操作，并可在需要时结合时间设置、二次确认或指定应用执行相关操作。",
        "该工具用于集中管理设备的显示与亮度设置，包括屏幕亮度调节、熄屏/休眠时间配置及相关策略控制。用户可根据环境光和使用习惯调整显示效果，以平衡视觉体验与能耗。同时，该工具支持功能开关、参数设置、状态查询。",
        "该工具提供对移动数据及流量管理相关功能的综合管理与控制功能。支持移动数据的开启与关闭、流量卡切换、流量使用情况查询、剩余流量与流量账单查看、流量套餐限额提醒设置、流量控制与排行查看、流量校准、省流量模式管理等操作，并支持结合指定应用执行相关操作。",
        "该工具提供对设备互动屏保功能(一种屏幕保护程序，它会在手机锁屏状态下显示动态效果，并且可以与用户进行互动。)进行管理与控制能力。该工具支持对互动屏保功能的开启与关闭、展示样式及交互规则的设置，以及当前状态的查询，并可结合指定应用对其在互动屏保中的内容或效果进行管理。",
        "该工具提供对电子书模式的统一管理与控制支持，适用于长时间阅读文字内容时提升视觉舒适度的使用场景。电子书模式通过模拟电子阅读器的显示效果，减少视觉疲劳并提升阅读体验。该工具支持对电子书模式功能的开启与关闭、相关显示参数的设置以及当前状态的查询，并可结合指定应用对其在阅读类场景中的启用情况进行管理。",
        "用于查询、缴纳生活账单的工具，支持的账单类型为：还款、话费、流量、水电燃、其他账单。账单应为生活中的周期性费用，不适用于一次性缴费或付款。能力边界：所有账单类型的查、缴都支持的app为支付宝；话费、流量账单还额外支持中国移动app，且仅限于查用户手机的话费流量剩余情况；其他应用不支持",
        "该工具提供对飞行模式功能的统一管理与控制能力。开启飞行模式后，设备将暂时停用蜂窝网络、无线数据连接等通信能力。该工具支持飞行模式的开启与关闭、参数设置以及当前状态查询，并可结合指定应用执行相关操作。",
        "该工具提供对WLAN（无线网络、WiFi）及其相关能力的统一管理与控制。支持对 WLAN 的开启与关闭、参数设置与状态查询，并可对 WLAN 使用的流量与流量提醒进行管理。",
        "本工具提供蓝牙设备管理功能，支持打开/关闭蓝牙、设置参数、查看当前状态(当前蓝牙状态，已配对设备和可用设备列表)、搜索周边蓝牙设备，并能管理已接收的文件。",
        "该工具提供对设备存储空间的综合管理与清理优化能力。工具支持查看设备的总存储空间、已用空间与可用空间情况，并对存储内容进行分类管理与清理。工具支持按不同文件类型对存储占用进行精细化分析，包括图片、重复图片、视频、音频、应用、大文件、安装包、卸载残留以及不常用应用等内容，并且同时支持手动清理与自动清理两种方式。",
        "该工具用于管理设备中的游戏管家与游戏空间功能，以优化游戏体验与系统性能。游戏管家可在游戏运行时提供性能调度与资源优化支持；游戏空间可集中管理游戏应用，方便快速启动和统一设置。用户可通过该工具开启、关闭、配置及查询相关功能。",
        "该工具提供对设备定位服务功能的管理与控制能力。通过该工具，用户可以对定位服务进行开启与关闭、相关权限或策略的设置，以及当前定位服务状态的查询。",
        "该工具提供对系统多任务栏功能的管理与控制能力。多任务栏用于展示当前正在运行或可快速访问的应用窗口，支持不同任务间高效切换。该工具支持对多任务栏功能的开启与关闭、显示与使用方式的设置，以及当前状态的查询，并可结合指定应用对多任务栏的交互行为进行相关管理。",
        "本工具用于管理设备的降噪模式，优化不同环境下的听音体验。通过音频处理技术，可降低背景噪音，提升音乐、通话等内容的清晰度。同时提供透传模式，便于感知环境声音；以及正常模式，关闭降噪与透传功能。支持对降噪模式的开关、参数设置和状态查询。",
        "本工具用于管理设备定时开关机功能，用户可设置固定时间或周期计划，实现设备自动启闭，从而节省能源、提升使用便利性。支持功能开关、参数设置、状态查询。",
        "该工具用于管理设备的户外模式，帮助用户在户外活动、强光或移动场景下优化设备使用体验。户外模式可自动识别环境并调节设备设置，以增强户外条件下的可视性、操作性和稳定性。工具支持开启、关闭、设置参数和查询状态。",
        "该工具用于管理设备的智慧感知功能，该功能基于眼动追踪技术，通过实时识别用户视线与注视行为，实现以双眼注视参与屏幕交互，为阅读、浏览、内容识别等场景提供智能辅助。主要能力包括：智慧感知总控、自适应注视保亮、智慧识码与眼动翻书等。用户可通过工具开启/关闭功能、调整参数、查询状态。",
        "本工具支持对隐私进行操作，支持查询隐私访问记录和开启隐私空间。，支持设置、查询、打开、关闭等操作。",
        "该工具提供对散热风扇的统一控制与管理，支持开关、参数设置及状态查询，并可直接跳转至控制页面进行调整。"]

    scores = rerank_scores(query, documents)

    results = list(zip(documents, scores))
    results.sort(key=lambda x: x[1], reverse=True)

    print("\n===== Reranker 排序结果 =====")
    for i, (doc, score) in enumerate(results, 1):
        print(f"\nRank {i} | score={score:.6f}")
        print(doc)
