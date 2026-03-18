import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import accuracy_score
import os

# ===================== 全局设置 =====================
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'Heiti TC']  # Mac中文配置
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)  # 固定随机种子


# ===================== K-Means核心函数 =====================
def kmeans(X, k, max_iter=100, tol=1e-6, init_centers=None):
    """
    手动实现K-Means (Lloyd算法)
    :param X: 数据 (n_samples, n_features)
    :param k: 聚类数
    :param max_iter: 最大迭代次数
    :param tol: 收敛阈值
    :param init_centers: 自定义初始中心
    :return: 聚类标签, 聚类中心
    """
    n_samples, n_features = X.shape

    # 初始化聚类中心
    if init_centers is None:
        centroids = X[np.random.choice(n_samples, k, replace=False)]
    else:
        centroids = init_centers.copy()

    for _ in range(max_iter):
        # 1. 分配：计算距离，分配到最近簇
        distances = np.sqrt(((X - centroids[:, np.newaxis]) ** 2).sum(axis=2))
        labels = np.argmin(distances, axis=0)

        # 2. 更新：计算新中心
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])

        # 3. 收敛判断
        if np.linalg.norm(new_centroids - centroids) < tol:
            break
        centroids = new_centroids

    return labels, centroids


# ===================== 实验1：概率分布生成与协方差矩阵观察 =====================
def experiment1():
    print("=== 实验1：协方差矩阵与高斯分布 ===")
    mean = [0, 0]
    n_samples = 200

    # 4种协方差矩阵
    cov_configs = {
        "各向同性": np.array([[1, 0], [0, 1]]),
        "非相关各向异性": np.array([[2, 0], [0, 1]]),
        "相关各向异性(同方差)": np.array([[1, 0.5], [0.5, 1]]),
        "相关各向异性(异方差)": np.array([[2, 0.8], [0.8, 1]])
    }
    # 给每个分布分配不同颜色
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    plt.figure(figsize=(12, 10))
    for idx, (name, cov) in enumerate(cov_configs.items(), 1):
        data = np.random.multivariate_normal(mean, cov, n_samples)
        plt.subplot(2, 2, idx)
        plt.scatter(data[:, 0], data[:, 1], alpha=0.6, color=colors[idx - 1])
        plt.title(f"{name}\n{cov}")
        plt.grid(alpha=0.3)
        plt.axis('equal')

    plt.tight_layout()
    plt.savefig("experiment1_cov.png", dpi=300)
    plt.show()


# ===================== 实验2：手动实现K-Means =====================
def experiment2():
    print("\n=== 实验2：K-Means算法实现 ===")
    # 生成4簇高斯数据
    means = np.array([[0, 0], [3, 1], [1, 4], [4, 4]])
    cov = np.array([[1, 0], [0, 1]])
    data_list = [np.random.multivariate_normal(m, cov, 200) for m in means]
    X = np.vstack(data_list)

    # 任务A：K=4
    labels4, centers4 = kmeans(X, 4)
    # 任务B：K=8
    labels8, centers8 = kmeans(X, 8)
    # 任务C：不同初始中心
    init2 = X[np.random.choice(len(X), 4, replace=False)]
    labels4_2, centers4_2 = kmeans(X, 4, init_centers=init2)

    # 可视化
    plt.figure(figsize=(15, 10))
    plt.subplot(221);
    plt.scatter(X[:, 0], X[:, 1], c=labels4, cmap='viridis');
    plt.scatter(centers4[:, 0], centers4[:, 1], c='red', marker='X', s=200);
    plt.title("K=4")
    plt.subplot(222);
    plt.scatter(X[:, 0], X[:, 1], c=labels8, cmap='viridis');
    plt.scatter(centers8[:, 0], centers8[:, 1], c='red', marker='X', s=200);
    plt.title("K=8")
    plt.subplot(223);
    plt.scatter(X[:, 0], X[:, 1], c=labels4_2, cmap='viridis');
    plt.scatter(centers4_2[:, 0], centers4_2[:, 1], c='red', marker='X', s=200);
    plt.title("K=4(不同初始中心)")
    plt.subplot(224);
    plt.scatter(X[:, 0], X[:, 1], c=np.repeat(range(4), 200), cmap='viridis');
    plt.title("真实标签")
    plt.tight_layout();
    plt.show()


# ===================== 实验3：像素级色彩量化 =====================
def experiment3(img_path="实验02-菜市场.jpg", k=7):
    print("\n=== 实验3：图像色彩量化 ===")
    # 任务A：读取并reshape
    img = Image.open(img_path)
    img_np = np.array(img)
    H, W, C = img_np.shape
    pixels = img_np.reshape(-1, 3).astype(np.float32)

    # 任务B：K-Means聚类
    labels, centers = kmeans(pixels, k)

    # 任务C：3D可视化
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    sample = np.random.choice(len(pixels), 5000, replace=False)
    ax.scatter(pixels[sample, 0], pixels[sample, 1], pixels[sample, 2], c=labels[sample], alpha=0.6)
    ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], c='red', marker='X', s=200)
    ax.set_xlabel("R");
    ax.set_ylabel("G");
    ax.set_zlabel("B")
    plt.title("像素颜色3D聚类")
    plt.show()

    # 任务D：重构图像
    centers_int = np.clip(centers, 0, 255).astype(np.uint8)
    img_quant = centers_int[labels].reshape(H, W, 3)

    # 对比显示
    plt.figure(figsize=(12, 5))
    plt.subplot(121);
    plt.imshow(img_np);
    plt.title("原图")
    plt.subplot(122);
    plt.imshow(img_quant);
    plt.title(f"量化K={k}")
    plt.tight_layout();
    plt.show()


# ===================== 实验4：本地100张图片聚类（核心修改） =====================
def experiment4(img_folder="image_dataset", k=2, target_size=(64, 64)):
    print("\n=== 实验4：本地100张图片聚类 ===")

    # 步骤1：读取本地图片并提取特征
    img_paths = [os.path.join(img_folder, f) for f in os.listdir(img_folder)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    # 确保读取到图片（最多取100张）
    img_paths = img_paths[:100]
    if len(img_paths) == 0:
        print("⚠️ 错误：image_dataset文件夹里没找到图片！")
        return
    print(f"✅ 成功读取 {len(img_paths)} 张图片")

    # 步骤2：提取特征（展平为一维向量）
    features = []
    img_list = []  # 保存缩放后的图片，用于后续可视化
    for path in img_paths:
        try:
            img = Image.open(path).convert('RGB')  # 统一转RGB
            img = img.resize(target_size)  # 统一尺寸
            img_np = np.array(img).astype(np.float32)
            feat = img_np.reshape(-1)  # 展平：(64,64,3) → (12288,)
            features.append(feat)
            img_list.append(img_np)
        except Exception as e:
            print(f"⚠️ 跳过损坏图片 {path}：{e}")

    features = np.array(features)
    if len(features) == 0:
        print("⚠️ 错误：没有可用的图片特征！")
        return

    # 步骤3：K-Means聚类（默认K=2，可改）
    labels, centers = kmeans(features, k)

    # 步骤4：统计每个聚类的图片数量
    for i in range(k):
        count = np.sum(labels == i)
        print(f"📊 聚类{i + 1}：{count} 张图片")

    # 步骤5：可视化聚类中心（还原成图片）
    plt.figure(figsize=(10, 5))
    for i in range(k):
        center_img = centers[i].reshape(target_size[0], target_size[1], 3)
        center_img = np.clip(center_img, 0, 255).astype(np.uint8)  # 修正像素值范围
        plt.subplot(1, k, i + 1)
        plt.imshow(center_img)
        plt.title(f"聚类中心{i + 1}")
        plt.axis('off')
    plt.tight_layout()
    plt.savefig("experiment4_cluster_centers.png", dpi=300)
    plt.show()

    # 步骤6：可选：展示每个聚类的前3张图片（直观查看聚类效果）
    plt.figure(figsize=(15, 5))
    for i in range(k):
        # 取该聚类的前3张图片
        cluster_imgs = [img_list[j] for j in range(len(labels)) if labels[j] == i][:3]
        for idx, img_np in enumerate(cluster_imgs):
            plt.subplot(k, 3, i * 3 + idx + 1)
            plt.imshow(img_np.astype(np.uint8))
            plt.title(f"聚类{i + 1}-示例{idx + 1}")
            plt.axis('off')
    plt.tight_layout()
    plt.savefig("experiment4_cluster_samples.png", dpi=300)
    plt.show()


# ===================== 运行所有实验 =====================
if __name__ == "__main__":
    experiment1()
    experiment2()
    experiment3()
    experiment4(k=2)  # K=2表示聚成2类，可改成3/4等