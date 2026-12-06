"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
from matplotlib.colors import ListedColormap

SPECIES_NAMES = ("setosa", "versicolor", "virginica")
SPECIES_COLORS = ("#a51d2d", "#1763a6", "#16804a")
REGION_COLORS = ("#f7d6d9", "#d5e7f6", "#d8efdc")
PROBABILITY_CMAP = "cividis"

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=ListedColormap(REGION_COLORS))
    for species, (name, color) in enumerate(zip(SPECIES_NAMES, SPECIES_COLORS)):
        points = X[y == species]
        ax.scatter(points[:, 0], points[:, 1], color=color, s=27,
                   edgecolors="white", linewidths=0.4, label=name)
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.legend(title="Observed species", loc="upper left")
    



# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    # 先设置一个统一的刻度
    levels = np.linspace(0,1,21)
    # 开始遍历三个类别
    for i, (ax, name) in enumerate(zip(axes, class_names)):
        # 提取当前类别的概率矩阵
        probability = probabilities[:,:,i]
        # 现在将x。y轴，可能性，刻度，以及颜色范围结合起来
        contour = ax.contourf(xx, yy, probability, levels=levels, cmap=PROBABILITY_CMAP, vmin=0, vmax=1)
        # 将类别的名字放到题目上，
        ax.set_title(f"{name} probability")
        # 设置坐标轴
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
    # 添加颜色条
    cbar = axes[0].figure.colorbar(contour, ax=axes, ticks=[0, 0.25, 0.5, 0.75, 1], pad=0.02)
    cbar.set_label("Probability")
    
    # raise NotImplementedError("TODO B: class probability maps")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    # X 的三列依次为：萼片宽度、花瓣长度、花瓣宽度
    # 先取出两类花的数据
    versicolor = X[y == 1]
    virginica = X[y == 2]

    # 画真实花朵的散点
    ax.scatter(
        versicolor[:, 0], versicolor[:, 1], versicolor[:, 2],
        color=SPECIES_COLORS[1],
        edgecolors="black",
        s=35,
        label="versicolor"
    )
    ax.scatter(
        virginica[:, 0], virginica[:, 1], virginica[:, 2],
        color=SPECIES_COLORS[2],
        edgecolors="black",
        s=35,
        label="virginica"
    )

    # 在萼片宽度和花瓣长度方向建立网格
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 30)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
    x2_grid, x3_grid = np.meshgrid(x2, x3)

    # 从模型中取出系数和截距
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 在决策边界上，w2*x2 + w3*x3 + w4*x4 + b = 0
    # 根据 x2 和 x3，计算边界平面对应的 x4
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4

    # 不显示超出观察范围的平面部分
    x4_grid = np.ma.masked_outside(
        x4_grid,
        X[:, 2].min() - 0.2,
        X[:, 2].max() + 0.2
    )

    # 画半透明的分类边界平面
    ax.plot_surface(
        x2_grid, x3_grid, x4_grid,
        color="gray",
        alpha=0.18
    )

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.view_init(elev=22, azim=-65)
    ax.set_title("3D Decision Boundary")
    ax.legend()
    # raise NotImplementedError("TODO C: 3D decision boundary")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    # 分别在三个特征的取值范围内生成坐标
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 7)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 9)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 7)

    # 组合出三维空间中的采样点
    x2_grid, x3_grid, x4_grid = np.meshgrid(
        x2, x3, x4, indexing="ij"
    )

    # 每一行表示一个位置：[萼片宽度, 花瓣长度, 花瓣宽度]
    probes = np.column_stack([
        x2_grid.ravel(),
        x3_grid.ravel(),
        x4_grid.ravel()
    ])

    # 找到 virginica（类别 2）在概率结果中的列
    virginica_column = np.where(model.classes_ == 2)[0][0]
    probabilities = model.predict_proba(probes)[:, virginica_column]

    # 用颜色表示每个空间采样点属于 virginica 的概率
    points = ax.scatter(
        probes[:, 0], probes[:, 1], probes[:, 2],
        c=probabilities,
        cmap="cividis",
        vmin=0,
        vmax=1,
        s=18,
        alpha=0.22
    )

    # 添加概率颜色条
    from matplotlib.cm import ScalarMappable
    color_scale = ScalarMappable(norm=points.norm, cmap=points.cmap)
    cbar = ax.figure.colorbar(color_scale, ax=ax, shrink=0.65, pad=0.1)
    cbar.set_label("P(virginica)")

    # 叠加真实花朵的位置
    versicolor = X[y == 1]
    virginica = X[y == 2]

    ax.scatter(
        versicolor[:, 0], versicolor[:, 1], versicolor[:, 2],
        color=SPECIES_COLORS[1],
        edgecolors="black",
        s=35,
        label="versicolor"
    )
    ax.scatter(
        virginica[:, 0], virginica[:, 1], virginica[:, 2],
        color=SPECIES_COLORS[2],
        edgecolors="black",
        s=35,
        label="virginica"
    )

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.view_init(elev=22, azim=-65)
    ax.set_title("3D Probability of Virginica")
    ax.legend()
    # raise NotImplementedError("TODO D: 3D probability view")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")

def plot_combined_3d(ax, model, X, y):
    # 先绘制概率采样点、真实花朵和颜色条
    plot_probability_3d(ax, model, X, y)

    # 重新生成决策边界平面
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 30)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
    x2_grid, x3_grid = np.meshgrid(x2, x3)

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4

    # 限制平面显示范围
    x4_grid = np.ma.masked_outside(
        x4_grid,
        X[:, 2].min() - 0.2,
        X[:, 2].max() + 0.2
    )

    # 在概率图上叠加半透明的边界平面
    ax.plot_surface(
        x2_grid, x3_grid, x4_grid,
        color="gray",
        alpha=0.18
    )

    ax.set_title("Decision Boundary and Probabilities")
