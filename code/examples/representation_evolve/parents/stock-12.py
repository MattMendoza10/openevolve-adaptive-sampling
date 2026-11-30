import random
import math

def solve(objective):
    # Reverting to the proven 36 jittered grid points + 28 local refinement steps 
    # configuration which achieved the highest score (0.7012).
    best_v, best_x, best_y = float('inf'), 0.0, 0.0
    
    grid = 6
    step_size = 10.0 / grid
    for i in range(grid):
        for j in range(grid):
            x = max(-5.0, min(5.0, -5.0 + (i + random.random()) * step_size))
            y = max(-5.0, min(5.0, -5.0 + (j + random.random()) * step_size))
            v = objective(x, y)
            if v < best_v:
                best_v, best_x, best_y = v, x, y

    step = 1.0
    for _ in range(28):
        angle = random.uniform(0, 6.283185307179586)
        r = random.uniform(0.0, step)
        nx = max(-5.0, min(5.0, best_x + r * math.cos(angle)))
        ny = max(-5.0, min(5.0, best_y + r * math.sin(angle)))
        
        v = objective(nx, ny)
        if v < best_v:
            best_v, best_x, best_y = v, nx, ny
        step *= 0.93

    return (best_x, best_y)