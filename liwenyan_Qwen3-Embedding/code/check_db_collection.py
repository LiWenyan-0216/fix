from tcvectordb import VectorDBClient
from tcvectordb.model.database import Database
from tcvectordb.model.collection import Collection

# =====================================================
# 1. 连接配置
# =====================================================
client = VectorDBClient(
    url="http://10.71.132.40",
    username="root",
    password="jNFMJYbYNtka34FU1RgOHvG9vohSxv8WDVME4RdZ"
)

# =====================================================
# 2. 列出所有数据库 + collection 统计
# =====================================================
db_list = client.list_databases()
print(f"\n✅ 当前数据库数量: {len(db_list)}\n")

total_collections = 0
db_collection_stat = []  # (db_name, collection_count)

for db in db_list:
    try:
        # ✅ list_databases 返回的是 Database 对象
        assert isinstance(db, Database)

        db_name = db.database_name   # ✅ 正确拿名字
        collections = db.list_collections()
        count = len(collections)

        total_collections += count
        db_collection_stat.append((db_name, count))

        print("=" * 60)
        print(f"数据库: {db_name}")
        print(f"collection 数量: {count}")

        for c in collections[:20]:
            assert isinstance(c, Collection)
            print("  -", c.collection_name)   # ✅ 关键修正点

        if count > 100:
            print("⚠️  collection 数量异常，疑似历史数据堆积")

    except Exception as e:
        print(f"❌ 访问数据库失败: {e}")

# =====================================================
# 3. 汇总统计
# =====================================================
print("\n" + "=" * 60)
print("📊 汇总统计")
print(f"✅ 全局 collection 总数: {total_collections}")

print("\n🔥 collection 数量 TOP 5 的数据库:")
for db_name, count in sorted(db_collection_stat, key=lambda x: x[1], reverse=True)[:5]:
    print(f"  - {db_name}: {count}")


# =====================================================
# 3. 追加：检查 database 名以 tool_knowledge 开头的
# =====================================================
print("\n" + "=" * 60)
print("🔍 开始检查 database 名以 tool_knowledge 开头的")
print("=" * 60)

MAX_PRINT = 5  # 每个 collection 抽样打印条数

for db in db_list:
    # ✅ 只处理 tool_knowledge* 的 database
    if not db.database_name.startswith("tool_knowledge"):
        continue

    print("\n" + "=" * 60)
    print(f"📦 数据库: {db.database_name}")
    print("=" * 60)

    try:
        collections = db.list_collections()
        print(f"✅ collection 数量: {len(collections)}")

        for c in collections:
            assert isinstance(c, Collection)
            print("\n" + "-" * 50)
            print(f"📂 collection: {c.collection_name}")

            try:
                # ✅ 通过 Collection 查询
                results = c.query(limit=MAX_PRINT)

                if not results:
                    print("  (空 collection)")
                    continue

                # =================================================
                # 1️⃣ 打印列名（字段）
                # =================================================
                first_item = results[0]
                columns = list(first_item.keys())

                print("\n  🧱 字段（columns）:")
                for col in columns:
                    print(f"    - {col}")

                # =================================================
                # 2️⃣ 打印前 5 行数据
                # =================================================
                print("\n  📄 数据样例 (最多 5 行):")

                for i, item in enumerate(results):
                    print(f"\n  ▶ 行 {i + 1}")
                    for col in columns:
                        value = item.get(col)

                        # 控制日志大小
                        if isinstance(value, str):
                            value = value[:200]
                        elif isinstance(value, dict):
                            value = str(value)[:200]

                        print(f"    {col}: {value}")

            except Exception as e:
                print(f"  ❌ collection 查询失败: {e}")

    except Exception as e:
        print(f"❌ 访问数据库失败: {e}")

print("\n✅ tool_knowledge* 数据库检查完成\n")
