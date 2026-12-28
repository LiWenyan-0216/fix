import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

font = FontProperties(fname="/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
plt.rcParams["axes.unicode_minus"] = False


# 根据区间动态构建x轴
def build_fake_x_and_ticks(intervals):
    plot_x = []
    tick_positions = []
    tick_labels = []
    current_pos = 0
    last_right = None

    for item in intervals:
        item = str(item).strip()

        if item == "nan":
            continue
        # 处理单值区间，例如 [-0.1] / [1.0]
        if re.fullmatch(r"\[.*\]", item) and "," not in item:
            nums = re.findall(r"-?\d+\.?\d*", item)
            if len(nums) == 0:
                continue
            if len(tick_labels) == 0 or tick_labels[-1] != nums[0]:
                tick_positions.append(current_pos)
                tick_labels.append(nums[0])
            plot_x.append(current_pos)
            current_pos += 1
            continue

        # 处理普通区间，例如 [0.0,0.1)
        nums = re.findall(r"-?\d+\.?\d*", item)
        if len(nums) >= 2:
            left = nums[0]
            right = nums[1]
            if len(tick_labels) == 0 or tick_labels[-1] != left:
                tick_positions.append(current_pos)
                tick_labels.append(left)
            plot_x.append(current_pos + 0.5)
            last_right = right
            current_pos += 1        
    if last_right is not None:
        if len(tick_labels) == 0 or tick_labels[-1] != last_right:
            tick_positions.append(current_pos)
            tick_labels.append(last_right)
    return plot_x, tick_positions, tick_labels


# 添加折线文本标签
def add_labels(x, y):
    if len(y) == 0:
        return
    offset = max(y) * 0.02 if max(y) > 0 else 0.001
    for xi, yi in zip(x, y):
        plt.text(xi, yi + offset, f"{yi:.2%}", fontsize=10, ha="center", va="bottom", fontproperties=font, fontweight="bold")


# 绘制折线图
def plot_chart(plot_x, tick_positions, tick_labels, y1, y2, title, save_path):
    plt.figure(figsize=(18, 10))
    plt.plot(plot_x, y1, color="blue", marker="o", linewidth=2.5, markersize=9, label="单轮任务数据集")
    plt.plot(plot_x, y2, color="red", marker="s", linewidth=2.5, markersize=9, label="Skill数据集")
    add_labels(plot_x, y1)
    add_labels(plot_x, y2)
    plt.xlabel("分数区间", fontproperties=font, fontsize=16)
    plt.ylabel("占比", fontproperties=font, fontsize=16)
    plt.title(title, fontproperties=font, fontsize=20, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(prop=font, fontsize=14)
    plt.xticks(tick_positions, tick_labels, fontsize=11)
    plt.yticks(fontsize=11)
    plt.xlim(min(tick_positions) - 0.5, max(tick_positions) + 0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"saved: {save_path}")


# 绘制对比折线图
def draw_compare_line_charts(excel_path, output_dir, sheet_name="Sheet1"):
    left_df = pd.read_excel(excel_path, usecols="A:G", sheet_name=sheet_name, header=1)
    right_df = pd.read_excel(excel_path, usecols="H:N", sheet_name=sheet_name, header=1)
    intervals = left_df.iloc[:, 0].astype(str).tolist()
    plot_x, tick_positions, tick_labels = build_fake_x_and_ticks(intervals)
    # 直接读取占比列（不再重新计算）
    left_top1 = left_df.iloc[:, 2].astype(float).tolist()
    right_top1 = right_df.iloc[:, 2].astype(float).tolist()
    left_top5 = left_df.iloc[:, 4].astype(float).tolist()
    right_top5 = right_df.iloc[:, 4].astype(float).tolist()
    left_real = left_df.iloc[:, 6].astype(float).tolist()
    right_real = right_df.iloc[:, 6].astype(float).tolist()
    plot_chart(plot_x, tick_positions, tick_labels, left_top1, right_top1, f"{sheet_name}-TOP1占比分布", rf"{output_dir}/{sheet_name}-top1.png")
    plot_chart(plot_x, tick_positions, tick_labels, left_top5, right_top5, f"{sheet_name}-TOP5占比分布", rf"{output_dir}/{sheet_name}-top5.png")
    plot_chart(plot_x, tick_positions, tick_labels, left_real, right_real, f"{sheet_name}-真实工具占比分布", rf"{output_dir}/{sheet_name}-real_tool.png")


# 主函数
if __name__ == "__main__":
    excel_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260709_画图/完整_PA-Skills_统计.xlsx"
    output_dir = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260709_画图/交叉"
    draw_compare_line_charts(excel_path, output_dir, "4B-reranker-交叉")

    # excel_path = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260709_画图/skill&tool分数摸底_V3.xlsx"
    # output_dir = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260709_画图/V3"
    # draw_compare_line_charts(excel_path, output_dir, "4B-emb")
    # draw_compare_line_charts(excel_path, output_dir, "4B-reranker")
    # draw_compare_line_charts(excel_path, output_dir, "0.6B-emb")  