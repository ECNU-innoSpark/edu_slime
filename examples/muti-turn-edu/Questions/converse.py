import json

import pandas as pd


def convert_to_verl_format(input_file, output_file):
    """将数据转换为 veRL 需要的格式"""
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 转换格式：添加必要字段
    transformed_data = []
    for item in data:
        transformed_item = {
            "prompt": item["question"],  # veRL 需要 prompt 字段
            "data_source": "custom_dataset",  # 添加 data_source 字段
            "reward_model": {"ground_truth": ""},  # 添加 reward_model 字段（关键！）  # 空字符串，因为没有标准答案
            "id": item.get("id", None),  # 保留 id
        }
        transformed_data.append(transformed_item)

    # 保存为 parquet
    df = pd.DataFrame(transformed_data)
    df.to_parquet(output_file, index=False)

    print(f"✓ {output_file}")
    print(f"  - 记录数: {len(df)}")
    print(f"  - 列名: {df.columns.tolist()}")
    print(f"  - 示例:\n{df.head(2)}\n")

    return df


# 转换训练集
train_df = convert_to_verl_format(
    "examples/Contextualized_Questions/train.json", "examples/Contextualized_Questions/train.parquet"
)

# 转换验证集
val_df = convert_to_verl_format(
    "examples/Contextualized_Questions/val.json", "examples/Contextualized_Questions/val.parquet"
)

print("=" * 50)
print("数据转换完成！")
print("=" * 50)

# 验证 reward_model 字段
print("\n验证 reward_model 字段:")
print(f"训练集 reward_model 示例: {train_df['reward_model'].iloc[0]}")
print(f"验证集 reward_model 示例: {val_df['reward_model'].iloc[0]}")
