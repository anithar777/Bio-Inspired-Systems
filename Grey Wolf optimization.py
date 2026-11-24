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
    # Net power injection at buses 1 and 2 (Bus 0 is slack, angle theta_0 = 0)
    p_inj1 = pg1 - LOADS[1]
    p_inj2 = 0.0 - LOADS[2]

    # Build 2x2 reduced susceptance matrix B_red for buses 1 and 2
    b11 = 500.0 + 600.0
    b12 = -600.0
    b21 = -600.0
    b22 = 400.0 + 600.0

    # Solve 2x2 linear system using Cramer's rule
    det = b11 * b22 - b12 * b21
    theta1 = (p_inj1 * b22 - p_inj2 * b12) / det
    theta2 = (b11 * p_inj2 - b21 * p_inj1) / det
    thetas = [0.0, theta1, theta2]

    # Calculate line flows
    flows = []
    for u, v, b, limit in LINES:
        flow = abs(b * (thetas[u] - thetas[v]))
        flows.append(flow)
    return flows


def opf_fitness(pg):
    """Evaluates total fuel cost + constraint penalties."""
    # Clamp generator 1 within limits
    pg1 = max(P_MIN[1], min(P_MAX[1], pg[1]))

    # Slack generator balances total load
    total_load = sum(LOADS)
    pg0_raw = total_load - pg1

    # Penalty if slack generator exceeds limits
    slack_viol = max(0.0, P_MIN[0] - pg0_raw) + max(0.0, pg0_raw - P_MAX[0])
    pg0 = max(P_MIN[0], min(P_MAX[0], pg0_raw))

    # Calculate line flows and check thermal limits
    flows = solve_dc_power_flow(pg0, pg1)
    line_viol = 0.0
    for i, (_, _, _, limit) in enumerate(LINES):
        if flows[i] > limit:
            line_viol += (flows[i] - limit)

    # Calculate fuel cost ($/h)
    cost0 = GEN_COST[0][0] * (pg0 ** 2) + GEN_COST[0][1] * pg0 + GEN_COST[0][2]
    cost1 = GEN_COST[1][0] * (pg1 ** 2) + GEN_COST[1][1] * pg1 + GEN_COST[1][2]
    total_cost = cost0 + cost1

    penalty = 100000.0 * (slack_viol + line_viol)
    return total_cost + penalty, [pg0, pg1], total_cost, slack_viol, line_viol, flows


def gwo_opf(n_wolves=25, max_iter=100, seed=42):
    random.seed(seed)
    dim = len(P_MIN)

    # Initialize wolf population
    wolves = [
        [random.uniform(P_MIN[d], P_MAX[d]) for d in range(dim)]
        for _ in range(n_wolves)
    ]

    alpha_pos = [0.0] * dim
    alpha_score = float("inf")
    beta_pos = [0.0] * dim
    beta_score = float("inf")
    delta_pos = [0.0] * dim
    delta_score = float("inf")

    convergence = []

    for t in range(max_iter):
        # Evaluate fitness and update Alpha, Beta, Delta
        for i in range(n_wolves):
            for d in range(dim):
                wolves[i][d] = max(P_MIN[d], min(P_MAX[d], wolves[i][d]))

            fitness, _, _, _, _, _ = opf_fitness(wolves[i])

            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos[:]
                beta_score, beta_pos = alpha_score, alpha_pos[:]
                alpha_score, alpha_pos = fitness, wolves[i][:]
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos[:]
                beta_score, beta_pos = fitness, wolves[i][:]
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, wolves[i][:]

        convergence.append(alpha_score)
        a = 2.0 - t * (2.0 / max_iter)

        # Update wolf positions
        for i in range(n_wolves):
            for d in range(dim):
                r1, r2 = random.random(), random.random()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha_pos[d] - wolves[i][d])
                X1 = alpha_pos[d] - A1 * D_alpha

                r1, r2 = random.random(), random.random()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta_pos[d] - wolves[i][d])
                X2 = beta_pos[d] - A2 * D_beta

                r1, r2 = random.random(), random.random()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta_pos[d] - wolves[i][d])
                X3 = delta_pos[d] - A3 * D_delta

                new_val = (X1 + X2 + X3) / 3.0
                wolves[i][d] = max(P_MIN[d], min(P_MAX[d], new_val))

    _, best_pg, best_cost, slack_v, line_v, best_flows = opf_fitness(alpha_pos)
    return best_cost, best_pg, best_flows, slack_v, line_v, convergence


def draw_convergence_graph(curve):
    """Draws the GWO convergence curve using Python's built-in turtle module."""
    screen = turtle.Screen()
    screen.title("GWO Optimal Power Flow - Convergence Graph")
    screen.setup(width=760, height=520)
    screen.bgcolor("white")

    pen = turtle.Turtle()
    pen.speed(0)
    pen.hideturtle()

    # Plot area boundaries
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

    # Title and Axis Labels
    pen.penup()
    pen.goto(0, 210)
    pen.write("GWO Convergence Curve (Fuel Cost vs. Iteration)", align="center", font=("Arial", 13, "bold"))

    pen.goto(0, -215)
    pen.write("Iteration", align="center", font=("Arial", 11, "bold"))

    pen.goto(left - 25, 0)
    pen.write("Cost\n($/h)", align="right", font=("Arial", 10, "bold"))

    # Scale data points
    min_val = min(curve)
    max_val = max(curve)
    val_range = (max_val - min_val) if max_val != min_val else 1.0
    n_points = len(curve)

    # Draw Y-axis min and max labels
    pen.goto(left - 10, bottom - 5)
    pen.write(f"{min_val:.2f}", align="right", font=("Arial", 9, "normal"))
    pen.goto(left - 10, top - 5)
    pen.write(f"{max_val:.2f}", align="right", font=("Arial", 9, "normal"))

    # Draw X-axis start and end labels
    pen.goto(left, bottom - 20)
    pen.write("0", align="center", font=("Arial", 9, "normal"))
    pen.goto(right, bottom - 20)
    pen.write(str(n_points), align="center", font=("Arial", 9, "normal"))

    # Plot the convergence curve
    pen.color("blue")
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
    cost, dispatch, flows, slack_v, line_v, curve = gwo_opf()

    print("=== GWO Optimal Power Flow Results ===")
    print(f"Minimum Fuel Cost ($/h) : {cost:.2f}")
    print(f"Gen 0 Output (MW)       : {dispatch[0]:.2f}")
    print(f"Gen 1 Output (MW)       : {dispatch[1]:.2f}")
    print(f"Line Flows (MW)         : {[round(f, 2) for f in flows]}")
    print(f"Slack Violation (MW)    : {slack_v:.4f}")
    print(f"Line Violation (MW)     : {line_v:.4f}")

    # Opens a new window with the convergence graph
    draw_convergence_graph(curve)
