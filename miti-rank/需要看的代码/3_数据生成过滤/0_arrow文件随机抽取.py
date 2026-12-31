import os
from datasets import Dataset
import pyarrow as pa
import random


def sample_arrow_files(src_dir, dst_dir, sample_num=12):
    os.makedirs(dst_dir, exist_ok=True)
    for fname in os.listdir(src_dir):
        if not fname.endswith(".arrow"):
            continue
        src_path = os.path.join(src_dir, fname)
        dst_path = os.path.join(dst_dir, fname)
        # 读取 arrow
        dataset = Dataset.from_file(src_path)
        total = len(dataset)
        n = min(sample_num, total)
        indices = random.sample(range(total), n)
        sampled = dataset.select(indices)
        # 转回 arrow table
        table = sampled.data.table
        # 写回 arrow
        with pa.OSFile(dst_path, "wb") as sink:
            with pa.ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table)
        print(f"{fname}  原始:{total}  抽样:{n}")


if __name__ == "__main__":
    src_dir = "/opt/nas/p/liwenyan/0_ReasonRank/data/bright/xlangai___bright/examples/0.0.0/3066d29c9651a576c8aba4832d249807b181ecae"
    dst_dir = "/opt/nas/p/liwenyan/0_ReasonRank/data/bright/xlangai___bright/examples_sample"
    sample_arrow_files(src_dir, dst_dir, sample_num=12)
