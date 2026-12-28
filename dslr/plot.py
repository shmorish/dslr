from pathlib import Path

COLORS = {"Gryffindor": "red", "Hufflepuff": "gold", "Ravenclaw": "blue", "Slytherin": "green"}


def by_house(values, houses, house):
    return [v for v, h in zip(values, houses) if h == house and v is not None]


def show_or_save(plt, argv):
    """Save to argv[2] when given, else show; without a display save <script>.png instead."""
    if len(argv) <= 2 and plt.get_backend().lower() != "agg":
        plt.show()
        return
    out = argv[2] if len(argv) > 2 else Path(argv[0]).stem + ".png"
    plt.savefig(out, dpi=200)
    print(f"plot saved to {out}")
