import math
import random

def solve(objective):
    # Enhanced global-local hybrid: 36-point jittered grid + refined multi-basin CMA-like local search
    best_x, best_y = 0.0, 0.0
    min_val = float('inf')
    evaluated = 0
    grid_results = []
    
    coords = [-4.0, -2.4, -0.8, 0.8, 2.4, 4.0]
    for x in coords:
        for y in coords:
            if evaluated >= 36:
                break
            jx = max(-5.0, min(5.0, x + random.uniform(-0.38, 0.38)))
            jy = max(-5.0, min(5.0, y + random.uniform(-0.38, 0.38)))
            val = objective(jx, jy)
            evaluated += 1
            grid_results.append((val, jx, jy))
            if val < min_val:
                min_val, best_x, best_y = val, jx, jy
        if evaluated >= 36:
            break
            
    grid_results.sort(key=lambda t: t[0])
    top_candidates = []
    for val, x, y in grid_results:
        if all(math.hypot(x - cx, y - cy) > 0.95 for _, cx, cy in top_candidates):
            top_candidates.append((val, x, y))
        if len(top_candidates) >= 3:
            break
            
    if not top_candidates:
        top_candidates = [(min_val, best_x, best_y)]
        
    evals_left = 64 - evaluated
    allocations = [int(evals_left * 0.68), int(evals_left * 0.22)]
    allocations.append(evals_left - sum(allocations))
    
    for idx, (_, cx, cy) in enumerate(top_candidates):
        budget = allocations[idx] if idx < len(allocations) else 0
        if budget <= 0:
            continue
            
        curr_x, curr_y = cx, cy
        curr_val = objective(cx, cy)
        evaluated += 1
        
        if curr_val < min_val:
            min_val, best_x, best_y = curr_val, curr_x, curr_y
            
        step = 0.45
        for _ in range(budget - 1):
            if evaluated >= 64:
                break
            nx = max(-5.0, min(5.0, curr_x + random.gauss(0, step)))
            ny = max(-5.0, min(5.0, curr_y + random.gauss(0, step)))
            val = objective(nx, ny)
            evaluated += 1
            
            if val < curr_val:
                curr_x, curr_y = nx, ny
                curr_val = val
                step = min(2.2, step * 1.32)
            else:
                step = max(0.015, step * 0.68)
                
            if curr_val < min_val:
                min_val, best_x, best_y = curr_val, curr_x, curr_y

    while evaluated < 64:
        nx = max(-5.0, min(5.0, best_x + random.gauss(0, 0.08)))
        ny = max(-5.0, min(5.0, best_y + random.gauss(0, 0.08)))
        val = objective(nx, ny)
        evaluated += 1
        if val < min_val:
            min_val, best_x, best_y = val, nx, ny

    return (best_x, best_y)