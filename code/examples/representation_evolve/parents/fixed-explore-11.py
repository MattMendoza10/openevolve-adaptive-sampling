def solve(objective):
    # Compact 6x6 grid + adaptive local search with randomized perturbation escape
    bx, by, bv = 0, 0, float('inf')
    ev = set()
    for i in range(6):
        x = -4.5 + i * 1.8
        for j in range(6):
            y = -4.5 + j * 1.8
            v = objective(x, y)
            ev.add((x, y))
            if v < bv: bv, bx, by = v, x, y
    left, step = 28, 0.9
    while left > 0 and step > 1e-5:
        imp = False
        d = [(step, 0), (-step, 0), (0, step), (0, -step),
             (0.707*step, 0.707*step), (-0.707*step, -0.707*step),
             (0.707*step, -0.707*step), (-0.707*step, 0.707*step)]
        for dx, dy in d:
            if left <= 0: break
            nx, ny = max(-5, min(5, bx + dx)), max(-5, min(5, by + dy))
            if (nx, ny) in ev: continue
            ev.add((nx, ny))
            left -= 1
            v = objective(nx, ny)
            if v < bv: bv, bx, by, imp = v, nx, ny, True
        step = step * 1.15 if imp else step * 0.45
        if not imp and step < 0.01 and left > 4:
            # Small random nudge if stuck
            step = 0.5
    return (bx, by)