from matplotlib.axes import Axes


def add_height_brackets(ax: Axes, fontsize: float, lw: float = 0.7) -> None:
    """
    Draw bottom brackets indicating height = 1.0µm and height = 1.6µm assuming x positions [0..6] as in the
    current plots.
    """
    # Group 1: 1 µm
    ax.plot(
        [0.55, 3.45],
        [-0.15, -0.15],
        color="#333333",
        lw=lw,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
    )
    ax.plot(
        [0.55, 0.55],
        [-0.15, -0.12],
        color="#333333",
        lw=lw,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
    )
    ax.plot(
        [3.45, 3.45],
        [-0.15, -0.12],
        color="#333333",
        lw=lw,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
    )
    ax.text(
        2,
        -0.18,
        "height = 1.0µm",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=fontsize,
    )

    # Group 2: 1.6 µm
    ax.plot(
        [3.55, 6.45],
        [-0.15, -0.15],
        color="#333333",
        lw=lw,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
    )
    ax.plot(
        [3.55, 3.55],
        [-0.15, -0.12],
        color="#333333",
        lw=lw,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
    )
    ax.plot(
        [6.45, 6.45],
        [-0.15, -0.12],
        color="#333333",
        lw=lw,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
    )
    ax.text(
        5,
        -0.18,
        "height = 1.6µm",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=fontsize,
    )


def get_condition_order_and_labels():
    x_order = [
        "Control",
        "2um\n1000nm",
        "3um\n1000nm",
        "4um\n1000nm",
        "2um\n1600nm",
        "3um\n1600nm",
        "4um\n1600nm",
    ]
    xticks = ["Control", "2µm", "3µm", "4µm", "2µm", "3µm", "4µm"]
    return x_order, xticks


def get_shared_colors():
    shared_colors = {
        0: "#808080",  # Control
        1: "#FDCAAA",  # 2um, 1000nm
        2: "#FC9655",  # 3um, 1000nm
        3: "#FA6100",  # 4um, 1000nm
        4: "#B1CAFA",  # 2um, 1600nm
        5: "#6296F5",  # 3um, 1600nm
        6: "#1461F0",  # 4um, 1600nm
    }
    return shared_colors
