# borderline useless atp, used just for convenience.
def move_robot(direction: str, mvtime: float = 1.0, *, enqueue):
    return enqueue(direction=direction, mvtime=mvtime)
