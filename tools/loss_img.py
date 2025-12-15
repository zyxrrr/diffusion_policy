import json
import matplotlib.pyplot as plt

# 配置中文显示（如果需要显示中文，可取消以下注释）
# plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
# plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

def plot_train_loss(file_path, save_path="train_loss_plot.jpg"):
    """
    从文本文件读取训练损失数据并绘图保存

    参数:
        file_path (str): 包含JSON数据的文本文件路径
        save_path (str): 图片保存路径（默认：train_loss_plot.jpg）
    """
    global_steps = []
    train_losses = []

    # 读取文件并解析每行的JSON数据
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            # 去除行首尾的空白字符（如换行、空格）
            line = line.strip()
            if not line:
                continue  # 跳过空行
            try:
                # 解析JSON字符串为字典
                data = json.loads(line)
                # 提取数据（添加键存在性检查，避免数据格式错误）
                if "global_step" in data and "train_loss" in data:
                    global_steps.append(data["global_step"])
                    train_losses.append(data["train_loss"])
                else:
                    print(f"警告：行数据缺少关键键值：{line}")
            except json.JSONDecodeError as e:
                print(f"警告：JSON解析失败，跳过该行：{line}，错误：{e}")

    # 检查是否有数据
    if not global_steps or not train_losses:
        print("错误：未读取到有效数据，无法绘图")
        return

    # 创建画布并绘图
    num = 2000
    plt.figure(figsize=(10, 6))  # 设置画布大小（宽10，高6）
    plt.plot(global_steps[:num], train_losses[:num], marker="o", linestyle="-", color="b", label="Train Loss")

    # 设置图表标题和轴标签
    plt.title("Train Loss vs Global Step", fontsize=14)
    plt.xlabel("Global Step", fontsize=12)
    plt.ylabel("Train Loss", fontsize=12)

    # 添加网格和图例
    plt.grid(True, alpha=0.3)  # 网格透明度0.3，更美观
    plt.legend(loc="best")

    # 保存图片（dpi=300保证清晰度，bbox_inches="tight"防止标签被裁剪）
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()  # 关闭画布，释放资源

    print(f"图片已保存至：{save_path}")

# 主程序入口
if __name__ == "__main__":
    # 请将此处替换为你的文本文件路径
    input_file = "data/outputs/2025.12.01/10.10.01_train_diffusion_unet_hybrid_pusht_image/logs.json.txt"  # 示例：包含数据的文本文件
    plot_train_loss(input_file, "2-obs.jpg")
    input_file = "data/outputs/2025.12.11/22.22.20_train_diffusion_unet_hybrid_pusht_image/logs.json.txt"  # 示例：包含数据的文本文件
    plot_train_loss(input_file, "16-obs.jpg")