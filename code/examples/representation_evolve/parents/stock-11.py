import math
import random

def solve(objective):
    bx, by, bv = 0.0, 0.0, float('inf')
    ev = set()
    
    # Phase 1: 32 stratified global samples via 4x4 grid with jitter
    grid = [(i, j) for i in range(-2, 2) for j in range(-2, 2)] * 2
    random.shuffle(grid)
    for cx, cy in grid:
        if len(ev) >= 32: break
        x = max(-5.0, min(5.0, cx * 2.5 + 1.25 + random.uniform(-1.2, 1.2)))
        y = max(-5.0, min(5.0, cy * 2.5 + 1.25 + random.uniform(-1.2, 1.2)))
        if (x, y) not in ev:
            ev.add((x, y))
            v = objective(x, y)
            if v < bv: bv, bx, by = v, x, y

    while len(ev) < 32:
        x, y = random.uniform(-5.0, 5.0), random.uniform(-5.0, 5.0)
        if (x, y) not in ev:
            ev.add((x, y))
            v = objective(x, y)
            if v < bv: bv, bx, by = v, x, y

    # Phase 2: Concentric radial directional search with momentum & adaptive scaling
    step = 1.0
    angles = [i * math.pi / 4 for i in range(8)]
    while len(ev) < 64:
        imp = False
        candidates = []
        for a in angles:
            candidates.append((max(-5.0, min(5.0, bx + step * math.cos(a))),
                               max(-5.0, min(5.0, by + step * math.sin(a)))))
            candidates.append((max(-5.0, min(5.0, bx + (step * 0.5) * math.cos(a))),
                               max(-5.0, min(5.0, by + (step * 0.5) * math.sin(a)))))
        
        for cx, cy in candidates:
            if len(ev) >= 64: break
            if (cx, cy) not in ev:
                ev.add((cx, cy))
                v = objective(cx, cy)
                if v < bv:
                    bv, bx, by = v, cx, cy
                    imp = True
        
        if imp:
            step = min(3.0, step * 1.3)
        else:
            step *= 0.5
            if step < 1e-4:
                step = 1.2
                bx = max(-5.0, min(5.0, bx + random.uniform(-3.5, 3.5)))
                by = max(-5.0, min(5.0, by + random.uniform(-3.5, 3.5)))

    return (bx, by)