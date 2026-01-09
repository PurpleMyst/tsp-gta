# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "click>=8.1.7",
#     "matplotlib>=3.10.8",
#     "numpy>=2.4.0",
#     "ortools>=9.14.6206",
#     "pandas>=2.3.3",
#     "requests>=2.32.5",
#     "rich>=14.2.0",
#     "scipy>=1.16.3",
#     "seaborn>=0.13.2",
# ]
# ///
import json
import os
import re
from pathlib import Path

import click
import matplotlib.patheffects as mpe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from rich.console import Console
from scipy.spatial.distance import pdist, squareform


def fetch_github_dir(console, owner, repo, repo_path, local_dest):
    """
    Downloads a specific directory from a GitHub repo using the Content API.
    """
    if os.path.exists(local_dest):
        console.log(f"[yellow]Directory '{local_dest}' already exists. Skipping download.[/yellow]")
        return

    api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{repo_path}"
    response = requests.get(api_url)
    response.raise_for_status()

    os.makedirs(local_dest, exist_ok=True)

    for item in response.json():
        if item["type"] == "file":
            file_url = item["download_url"]
            file_path = os.path.join(local_dest, item["name"])

            console.log(f"[green]Downloading:[/green] {item['name']}")
            file_data = requests.get(file_url).content
            with open(file_path, "wb") as f:
                f.write(file_data)

        elif item["type"] == "dir":
            # Recursive call for subdirectories
            new_dest = os.path.join(local_dest, item["name"])
            fetch_github_dir(console, owner, repo, item["path"], new_dest)


def load_data(console: Console, data_path: Path) -> pd.DataFrame:
    points = []

    raw_data = data_path.read_text("utf-8")
    raw_data = re.sub(r"//.*?$", "", raw_data, flags=re.MULTILINE)  # Remove comments

    var_positions = [m.start() for m in re.finditer(r"var \w+ =", raw_data)]
    skipped = 0
    for i in range(len(var_positions)):
        start = var_positions[i]
        end = var_positions[i + 1] if i + 1 < len(var_positions) else len(raw_data)
        chunk = raw_data[start:end]
        match = re.search(r"var \w+ = ({.*})(?:;|$)", chunk, re.DOTALL | re.MULTILINE)
        assert match is not None, "Data format error"
        data = json.loads(match.group(1))
        for feature in data["features"]:
            if feature["geometry"]["type"] != "Point":
                skipped += 1
                continue
            c = feature["geometry"]["coordinates"]
            points.append(
                {
                    "x": c[0],
                    "y": c[1],
                    "z": c[2] if len(c) >= 3 else 0.0,
                }
            )

    if skipped > 0:
        console.log(f"[yellow]Skipped {skipped} non-Point features.[/yellow]")

    return pd.DataFrame(points)


def optimize_open_path(df: pd.DataFrame, fixed_start: bool = False) -> pd.DataFrame:
    """
    Optimizes the path. If fixed_start is True, the path is constrained
    to start at the first node in the DataFrame.
    """
    coords = df[["x", "y", "z"]].values
    n_real = len(coords)

    # 1. Distance Matrix + Dummy Node (Index 'n_real')
    # All distances to/from the dummy node are initially 0.
    dist_matrix = squareform(pdist(coords, metric="euclidean"))
    augmented_matrix = np.pad(dist_matrix, ((0, 1), (0, 1)), mode="constant", constant_values=0)

    # If we have a fixed start, we modify the Dummy node's outgoing costs.
    # The dummy node acts as the "depot". A loop is formed: Dummy -> Start -> ... -> End -> Dummy.
    # To force the path to start at index 0, we set the cost from Dummy to any node
    # other than 0 to a very high value (Infinity).
    if fixed_start:
        high_cost = 10**9  # Effectively infinity relative to map coordinates
        augmented_matrix[n_real, :] = high_cost  # Block all exits from dummy
        augmented_matrix[n_real, 0] = 0  # Allow exit only to Node 0

    # 2. OR-Tools Setup
    # manager(num_nodes, num_vehicles, depot_index)
    manager = pywrapcp.RoutingIndexManager(n_real + 1, 1, n_real)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        # Convert to int (OR-Tools works best with integers)
        return int(augmented_matrix[from_node][to_node] * 1000)

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # 3. Search Parameters
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    # Give it a small time limit for local search refinement
    search_parameters.time_limit.seconds = 5

    # 4. Solve
    solution = routing.SolveWithParameters(search_parameters)

    if not solution:
        raise RuntimeError("No solution found!")

    # 5. Extract Route
    index = routing.Start(0)
    route = []
    while not routing.IsEnd(index):
        node = manager.IndexToNode(index)
        if node < n_real:  # Exclude dummy node
            route.append(node)
        index = solution.Value(routing.NextVar(index))

    # Reorder DataFrame
    df_opt = df.iloc[route].reset_index(drop=True)

    return df_opt


def calculate_linear_distance(df):
    """Calculates sum of distances between sequential points (not a loop)."""
    coords = df[["x", "y", "z"]].values
    diffs = coords[1:] - coords[:-1]
    return np.sum(np.linalg.norm(diffs, axis=1))


@click.command()
@click.argument("marker_glob", default="*.js")
@click.option(
    "--start",
    nargs=2,
    type=float,
    help="Optional starting coordinates (x y). If provided, the path will start here.",
)
def main(marker_glob: str, start: tuple[float, float] | None) -> None:
    console = Console()

    Path("paths").mkdir(exist_ok=True)
    if not Path("map.png").exists():
        console.log("[red]Error: map.png not found![/red]")
        return
    fetch_github_dir(
        console, "interactive-game-maps", "grand_theft_auto_san_andreas", "marker", "marker"
    )

    # Use the glob provided by Click argument
    files = list(Path("marker").glob(marker_glob))
    if not files:
        console.log(f"[yellow]No files matched the glob '{marker_glob}' in marker/[/yellow]")
        return

    for data_path in files:
        console.log(f"\n[bold underline]Processing:[/bold underline] {data_path.name}")

        # Load
        with console.status("Loading data..."):
            try:
                df_raw = load_data(console, data_path)
            except Exception as e:
                console.log(f"[red]Error loading data: {e}[/red]")
                continue

            df_original = df_raw.reset_index(drop=True)

            # Insert Start Position if provided
            has_fixed_start = False
            if start:
                start_point = {"x": start[0], "y": start[1], "z": 0.0}
                # Prepend the start point to the DataFrame
                df_original = pd.concat(
                    [pd.DataFrame([start_point]), df_original], ignore_index=True
                )
                has_fixed_start = True
                console.log(f"[blue]Constraining start to:[/blue] {start_point}")

        # Optimize (Open TSP)
        with console.status("Optimizing path..."):
            # Pass the fixed_start flag to the optimizer
            df_optimized = optimize_open_path(df_original, fixed_start=has_fixed_start)
            dist_optimized = calculate_linear_distance(df_optimized)

        # Metrics
        console.log("[bold underline]Results[/bold underline]")
        console.log(f"• Total Distance:  [cyan]{dist_optimized:.2f}[/cyan]")

        # Visualization
        sns.set_theme(style="darkgrid")

        plt.clf()
        ax = plt.axes()

        img = plt.imread("map.png")
        extent = (-3000, 3000, -3000, 3000)
        ax.imshow(img, extent=extent, aspect="equal")

        # Plot Path
        ax.plot(
            df_optimized["x"],
            df_optimized["y"],
            c="black",
            lw=1,
            alpha=0.7,
            label="Path",
            path_effects=[mpe.withStroke(linewidth=1.5, foreground="white")],
        )

        # Plot Nodes
        for i, row in df_optimized.iterrows():
            ax.text(
                row["x"],
                row["y"],
                str(i) if has_fixed_start else str(i + 1),  # type: ignore
                fontsize=4,
                fontweight="bold",
                color="black",
                ha="center",
                va="center",
                zorder=15,
                path_effects=[mpe.withStroke(linewidth=1, foreground="white")],
            )

        # Start (Green Star) & End (Red X)
        # Note: If start is constrained, iloc[0] is the custom start point.
        ax.scatter(
            df_optimized.iloc[0]["x"],
            df_optimized.iloc[0]["y"],
            c="lime",
            s=200,
            marker="*",
            edgecolors="black",
            label="Start",
            zorder=10,
        )
        ax.scatter(
            df_optimized.iloc[-1]["x"],
            df_optimized.iloc[-1]["y"],
            c="red",
            s=150,
            marker="X",
            edgecolors="black",
            label="End",
            zorder=10,
        )

        padding = 0.1

        # Get bounds
        x_min, x_max = df_optimized["x"].min(), df_optimized["x"].max()
        y_min, y_max = df_optimized["y"].min(), df_optimized["y"].max()

        # Calculate ranges
        x_range = x_max - x_min
        y_range = y_max - y_min

        # Apply padding
        ax.set_xlim(max(-3000, x_min - x_range * padding), min(3000, x_max + x_range * padding))
        ax.set_ylim(max(-3000, y_min - y_range * padding), min(3000, y_max + y_range * padding))

        plt.legend()
        plt.tight_layout()
        plt.savefig(f"paths/{data_path.stem}_optimized_path.svg", dpi=300)


if __name__ == "__main__":
    main()
