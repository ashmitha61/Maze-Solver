from dataclasses import dataclass
from collections import deque
import heapq
import time

# ==========================
# STATE
# ==========================

@dataclass(frozen=True)
class State:
    row: int
    col: int


# ==========================
# MAZE
# ==========================

class Maze:

    def __init__(self, grid, restricted_cells=None):
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0])

        self.restricted_cells = restricted_cells if restricted_cells else set()

    def is_valid(self, state):

        return (
            0 <= state.row < self.rows
            and 0 <= state.col < self.cols
            and self.grid[state.row][state.col] == 0
            and state not in self.restricted_cells
        )

    def neighbors(self, state):

        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        result = []

        for dr, dc in directions:

            nxt = State(
                state.row + dr,
                state.col + dc
            )

            if self.is_valid(nxt):
                result.append(nxt)

        return result


# ==========================
# SEARCH AGENT
# ==========================

class SearchAgent:

    def __init__(self, maze):
        self.maze = maze

    def reconstruct(self, parent, goal):

        path = []

        current = goal

        while current is not None:
            path.append(current)
            current = parent[current]

        path.reverse()

        return path

    # ----------------------
    # BFS
    # ----------------------

    def bfs(self, start, goal):

        queue = deque([start])

        visited = {start}

        parent = {start: None}

        expanded = 0

        while queue:

            current = queue.popleft()

            expanded += 1

            if current == goal:
                return self.reconstruct(parent, goal), expanded

            for nxt in self.maze.neighbors(current):

                if nxt not in visited:

                    visited.add(nxt)

                    parent[nxt] = current

                    queue.append(nxt)

        return None, expanded

    # ----------------------
    # DFS
    # ----------------------

    def dfs(self, start, goal):

        stack = [start]

        visited = {start}

        parent = {start: None}

        expanded = 0

        while stack:

            current = stack.pop()

            expanded += 1

            if current == goal:
                return self.reconstruct(parent, goal), expanded

            for nxt in reversed(self.maze.neighbors(current)):

                if nxt not in visited:

                    visited.add(nxt)

                    parent[nxt] = current

                    stack.append(nxt)

        return None, expanded

    # ----------------------
    # UCS
    # ----------------------

    def ucs(self, start, goal):

        pq = []

        counter = 0

        heapq.heappush(
            pq,
            (0, counter, start)
        )

        parent = {start: None}

        cost = {start: 0}

        expanded = 0

        while pq:

            current_cost, _, current = heapq.heappop(pq)

            expanded += 1

            if current == goal:
                return self.reconstruct(parent, goal), expanded

            for nxt in self.maze.neighbors(current):

                new_cost = current_cost + 1

                if (
                    nxt not in cost
                    or new_cost < cost[nxt]
                ):

                    cost[nxt] = new_cost

                    parent[nxt] = current

                    counter += 1

                    heapq.heappush(
                        pq,
                        (
                            new_cost,
                            counter,
                            nxt
                        )
                    )

        return None, expanded

    # ----------------------
    # HEURISTIC
    # ----------------------

    def heuristic(self, current, goal):

        return (
            abs(current.row - goal.row)
            + abs(current.col - goal.col)
        )

    # ----------------------
    # A*
    # ----------------------

    def astar(self, start, goal):

        pq = []

        counter = 0

        heapq.heappush(
            pq,
            (0, counter, start)
        )

        parent = {start: None}

        g_cost = {start: 0}

        expanded = 0

        while pq:

            _, _, current = heapq.heappop(pq)

            expanded += 1

            if current == goal:
                return self.reconstruct(parent, goal), expanded

            for nxt in self.maze.neighbors(current):

                new_cost = g_cost[current] + 1

                if (
                    nxt not in g_cost
                    or new_cost < g_cost[nxt]
                ):

                    g_cost[nxt] = new_cost

                    parent[nxt] = current

                    f = (
                        new_cost
                        + self.heuristic(
                            nxt,
                            goal
                        )
                    )

                    counter += 1

                    heapq.heappush(
                        pq,
                        (
                            f,
                            counter,
                            nxt
                        )
                    )

        return None, expanded


# ==========================
# DISPLAY MAZE
# ==========================

def display_maze(
        maze,
        path,
        start,
        checkpoint,
        goal
):

    path_set = set(path)

    print("\nMaze Visualization:\n")

    for r in range(maze.rows):

        for c in range(maze.cols):

            pos = State(r, c)

            if pos == start:
                print("S", end=" ")

            elif pos == checkpoint:
                print("C", end=" ")

            elif pos == goal:
                print("G", end=" ")

            elif pos in path_set:
                print("*", end=" ")

            elif pos in maze.restricted_cells:
                print("R", end=" ")

            elif maze.grid[r][c] == 1:
                print("#", end=" ")

            else:
                print(".", end=" ")

        print()


# ==========================
# RUN SELECTED ALGORITHM
# ==========================

def solve(agent, choice, start, goal):

    if choice == "1":
        return agent.bfs(start, goal)

    elif choice == "2":
        return agent.dfs(start, goal)

    elif choice == "3":
        return agent.ucs(start, goal)

    elif choice == "4":
        return agent.astar(start, goal)

    return None, 0


# ==========================
# MAIN
# ==========================

def main():

    print("\nAI MAZE SOLVER")
    print("Algorithms: BFS DFS UCS A*")

    rows = int(input("\nRows: "))
    cols = int(input("Cols: "))

    grid = []

    print("\nEnter Maze")

    for i in range(rows):

        row = list(
            map(
                int,
                input(
                    f"Row {i}: "
                ).split()
            )
        )

        grid.append(row)

    sr, sc = map(
        int,
        input(
            "\nStart (r c): "
        ).split()
    )

    gr, gc = map(
        int,
        input(
            "Goal (r c): "
        ).split()
    )

    energy_budget = int(
        input(
            "Energy Budget: "
        )
    )

    cr, cc = map(
        int,
        input(
            "Checkpoint (r c): "
        ).split()
    )

    checkpoint = State(cr, cc)

    n = int(
        input(
            "Restricted Cells Count: "
        )
    )

    restricted = set()

    for i in range(n):

        r, c = map(
            int,
            input(
                f"Restricted {i+1}: "
            ).split()
        )

        restricted.add(State(r, c))

    maze = Maze(
        grid,
        restricted
    )

    start = State(sr, sc)
    goal = State(gr, gc)

    if not maze.is_valid(start):
        print("Invalid Start")
        return

    if not maze.is_valid(goal):
        print("Invalid Goal")
        return

    if not maze.is_valid(checkpoint):
        print("Invalid Checkpoint")
        return

    print("\n1. BFS")
    print("2. DFS")
    print("3. UCS")
    print("4. A*")

    choice = input("Choice: ")

    algorithms = {
        "1": "BFS",
        "2": "DFS",
        "3": "UCS",
        "4": "A*"
    }

    agent = SearchAgent(maze)

    start_time = time.perf_counter()

    path1, exp1 = solve(
        agent,
        choice,
        start,
        checkpoint
    )

    path2, exp2 = solve(
        agent,
        choice,
        checkpoint,
        goal
    )

    end_time = time.perf_counter()

    if not path1 or not path2:

        print("\nNo Valid Path Found")
        return

    final_path = path1[:-1] + path2

    energy_used = len(final_path) - 1

    if energy_used > energy_budget:

        print("\nConstraint Violated!")
        print("Energy Budget Exceeded")
        print("Required:", energy_used)
        print("Available:", energy_budget)
        return

    print("\n" + "=" * 40)

    print("Algorithm:",
          algorithms[choice])

    print("\nPATH FOUND")

    print(
        [(p.row, p.col)
         for p in final_path]
    )

    print(
        "Path Length:",
        energy_used
    )

    print(
        "Nodes Expanded:",
        exp1 + exp2
    )

    print(
        "Runtime:",
        round(
            end_time - start_time,
            6
        ),
        "seconds"
    )

    display_maze(
        maze,
        final_path,
        start,
        checkpoint,
        goal
    )


if __name__ == "__main__":
    main()