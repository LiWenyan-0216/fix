"""创建示例输入 Excel"""
import pandas as pd

# 创建示例数据
data = {
    "query": [
        "不知道怎么排版好看，用AI文档功能，让它自动帮生成个漂亮的PPT模板和排版。",
        "帮我查一下最近三次英语口语练习的记录",
        "打开客厅的灯"
    ],
    "应召回工具": [
        '["yoyo_suggestions", "open_app", "check_todo"]',
        '["spoken_practice", "check_todo", "record"]',
        '["light_control", "switch", "home_device"]'
    ]
}

df = pd.DataFrame(data)
df.to_excel("/opt/nas/p/liwenyan/0_HA_测试_260717/example_input.xlsx", index=False)
print("示例文件已创建: /opt/nas/p/liwenyan/0_HA_测试_260717/example_input.xlsx")
print("\n内容预览:")
print(df)
