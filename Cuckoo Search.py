import random
import math
import turtle

# 1. Define DC Optimal Power Flow (DC-OPF) Test System (3-Bus System)
# Generator cost coefficients: C(P) = a * P^2 + b * P + c ($/h)
GEN_COST = [
    (0.015, 20.0, 0.0),  # Gen 0 at Bus 0 (Slack Bus)
    (0.025, 25.0, 0.0),  # Gen 1 at Bus 1
]
P_MIN = [50.0, 20.0]     # Minimum generation limits (MW)
P_MAX = [300.0, 200.0]   # Maximum generation limits (MW)

# Loads at Bus 0, Bus 1, Bus 2 (MW)
LOADS = [0.0, 80.0, 170.0]  # Total load = 250 MW

# Lines: (from_bus, to_bus, susceptance_B, thermal_limit_MW)
LINES = [
    (0, 1, 500.0, 150.0),
    (0, 2, 400.0, 180.0),
    (1, 2, 600.0, 120.0),
]


def solve_dc_power_flow(pg0, pg1):
    """Solves 3-bus DC power flow equations directly without NumPy."""
    p_inj1 = pg1 - LOADS[1]
    p_inj2 = 0.0 - LOADS[2]

    # Reduced susceptance matrix B_red for buses 1 and 2 (theta_0 = 0)
    b11 = 500.0 + 600.0
    b12 = -600.0
    b21 = -600.0
    b22 = 400.0 + 600.0

    # Solve 2x2 linear system using Cramer's rule
    det = b11 * b22 - b12 * b21
    theta1 = (p_inj1 * b22 - p_inj2 * b12) / det
    theta2 = (b11 * p_inj2 - b21 * p_inj1) / det
    thetas = [0.0, theta1, theta2]

    # Calculate power flow on each line
    flows = []
    for u, v, b, _ in LINES:
        flow = abs(b * (thetas[u] - thetas[v]))
        flows.append(flow)
    return flows


def opf_fitness(nest):
    """Evaluates total fuel cost + constraint penalties for a nest."""
    # Clamp Generator 1 output within limits
    pg1 = max(P_MIN[1], min(P_MAX[1], nest[1]))

    # Slack Generator 0 balances remaining system load
    total_load = sum(LOADS)
    pg0_raw = total_load - pg1

    # Penalty if slack generator exceeds its min/max limits
    slack_viol = max(0.0, P_MIN[0] - pg0_raw) + max(0.0, pg0_raw - P_MAX[0])
    pg0 = max(P_MIN[0], min(P_MAX[0], pg0_raw))

    # Check transmission line thermal limits
    flows = solve_dc_power_flow(pg0, pg1)
    line_viol = 0.0
    for i, (_, _, _, limit) in enumerate(LINES):
        if flows[i] > limit:
            line_viol += (flows[i] - limit)

    # Calculate total fuel cost ($/h)
    a0, b0, c0 = GEN_COST[0]
    a1, b1, c1 = GEN_COST[1]
    cost0 = a0 * (pg0 ** 2) + b0 * pg0 + c0
    cost1 = a1 * (pg1 ** 2) + b1 * pg1 + c1
    total_cost = cost0 + cost1

    penalty = 100000.0 * (slack_viol + line_viol)
    return total_cost + penalty, [pg0, pg1], total_cost, slack_viol, line_viol, flows


def levy_flight_step(beta=1.5):
    """Generates a random step size using Mantegna's algorithm for Levy flights."""
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2.0)
    den = math.gamma((1 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
    sigma_u = (num / den) ** (1.0 / beta)

    u = random.gauss(0, sigma_u)
    v = random.gauss(0, 1.0)
    step = u / (abs(v) ** (1.0 / beta))
    return step


def cuckoo_search_opf(n_nests=25, pa=0.25, max_iter=100, seed=42):
    """
    Cuckoo Search (CS) for Optimal Power Flow:
    - n_nests: number of host nests
    - pa: probability of alien egg discovery (fraction of worst nests abandoned)
    - max_iter: number of iterations
    """
    random.seed(seed)
    dim = len(P_MIN)

    # 3. Initialize Population of nests
    nests = [
        [random.uniform(P_MIN[d], P_MAX[d]) for d in range(dim)]
        for _ in range(n_nests)
    ]

    # 4. Evaluate initial fitness
    fitness_vals = [opf_fitness(nest)[0] for nest in nests]

    best_idx = fitness_vals.index(min(fitness_vals))
    best_nest = nests[best_idx][:]
    best_score = fitness_vals[best_idx]

    convergence = []

    # 7. Iterate
    for t in range(max_iter):
        # 5. Generate new solutions via Levy flights
        for i in range(n_nests):
            new_nest = nests[i][:]
            for d in range(dim):
                step_size = 0.05 * levy_flight_step() * (nests[i][d] - best_nest[d])
                new_nest[d] += step_size
                new_nest[d] = max(P_MIN[d], min(P_MAX[d], new_nest[d]))

            new_fit = opf_fitness(new_nest)[0]

            # Choose a random nest j to compare against
            j = random.randint(0, n_nests - 1)
            if new_fit < fitness_vals[j]:
                nests[j] = new_nest
                fitness_vals[j] = new_fit

        # 6. Abandon a fraction (pa) of worst nests and build new ones
        # Sort nest indices by fitness (best to worst)
        sorted_indices = sorted(range(n_nests), key=lambda k: fitness_vals[k])
        n_abandon = int(pa * n_nests)

        for idx in sorted_indices[-n_abandon:]:
            # Generate new nest via biased random walk
            r1 = random.randint(0, n_nests - 1)
            r2 = random.randint(0, n_nests - 1)
            step = random.random()

            abandoned_nest = []
            for d in range(dim):
                val = nests[idx][d] + step * (nests[r1][d] - nests[r2][d])
                val = max(P_MIN[d], min(P_MAX[d], val))
                abandoned_nest.append(val)

            nests[idx] = abandoned_nest
            fitness_vals[idx] = opf_fitness(abandoned_nest)[0]

        # Track the global best solution
        curr_best_idx = fitness_vals.index(min(fitness_vals))
        if fitness_vals[curr_best_idx] < best_score:
            best_score = fitness_vals[curr_best_idx]
            best_nest = nests[curr_best_idx][:]

        convergence.append(best_score)

    # 8. Output Best Solution details
    _, best_pg, best_cost, slack_v, line_v, best_flows = opf_fitness(best_nest)
    return best_cost, best_pg, best_flows, slack_v, line_v, convergence


def draw_convergence_graph(curve):
    """Draws the Cuckoo Search convergence curve using built-in turtle graphics."""
    screen = turtle.Screen()
    screen.title("Cuckoo Search OPF - Convergence Graph")
    screen.setup(width=760, height=520)
    screen.bgcolor("white")

    pen = turtle.Turtle()
    pen.speed(0)
    pen.hideturtle()

    left, right = -280, 300
    bottom, top = -170, 180

    # Draw Axes
    pen.pensize(2)
    pen.color("black")
    pen.penup()
    pen.goto(left, top)
    pen.pendown()
    pen.goto(left, bottom)
    pen.goto(right, bottom)

    # Title and Labels
    pen.penup()
    pen.goto(0, 210)
    pen.write("Cuckoo Search Convergence Curve (Fuel Cost vs. Iteration)", align="center", font=("Arial", 13, "bold"))

    pen.goto(0, -215)
    pen.write("Iteration", align="center", font=("Arial", 11, "bold"))

    pen.goto(left - 25, 0)
    pen.write("Cost\n($/h)", align="right", font=("Arial", 10, "bold"))

    min_val = min(curve)
    max_val = max(curve)
    val_range = (max_val - min_val) if max_val != min_val else 1.0
    n_points = len(curve)

    # Y-axis labels
    pen.goto(left - 10, bottom - 5)
    pen.write(f"{min_val:.2f}", align="right", font=("Arial", 9, "normal"))
    pen.goto(left - 10, top - 5)
    pen.write(f"{max_val:.2f}", align="right", font=("Arial", 9, "normal"))

    # X-axis labels
    pen.goto(left, bottom - 20)
    pen.write("0", align="center", font=("Arial", 9, "normal"))
    pen.goto(right, bottom - 20)
    pen.write(str(n_points), align="center", font=("Arial", 9, "normal"))

    # Plot curve
    pen.color("green")
    pen.pensize(2)
    for i, val in enumerate(curve):
        x = left + (i / (n_points - 1)) * (right - left)
        y = bottom + ((val - min_val) / val_range) * (top - bottom)
        if i == 0:
            pen.penup()
            pen.goto(x, y)
            pen.pendown()
        else:
            pen.goto(x, y)

    turtle.done()


if __name__ == "__main__":
    cost, dispatch, flows, slack_v, line_v, curve = cuckoo_search_opf()

    print("=== Cuckoo Search (CS) Optimal Power Flow Results ===")
    print(f"Minimum Fuel Cost ($/h) : {cost:.2f}")
    print(f"Gen 0 Output (MW)       : {dispatch[0]:.2f}")
    print(f"Gen 1 Output (MW)       : {dispatch[1]:.2f}")
    print(f"Line Flows (MW)         : {[round(f, 2) for f in flows]}")
    print(f"Slack Violation (MW)    : {slack_v:.4f}")
    print(f"Line Violation (MW)     : {line_v:.4f}")

    # Opens Turtle window with the convergence plot
    draw_convergence_graph(curve)
