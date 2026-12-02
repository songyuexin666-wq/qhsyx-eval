"""JAX-free validation helpers for directional elevator demonstrations."""


def floor_transitions(skill_rows, episode_id):
    transitions = []
    for row in skill_rows:
        if row['episode_id'] != episode_id:
            continue
        for receipt in row['receipts'].values():
            if receipt.get('effect') != 'shared_elevator_floor_transition':
                continue
            departure = int(receipt['departure_floor'])
            arrival = int(receipt['arrival_floor'])
            step = arrival - departure
            if step not in (-1, 1):
                raise ValueError('teacher trajectory contains a non-adjacent crossing')
            transitions.append(dict(
                departure_floor=departure, arrival_floor=arrival,
                direction='up' if step > 0 else 'down'))
    return transitions


def directional_targets_reached(episodes, total, up, down):
    successful = [row for row in episodes if row['task_complete']]
    return (sum(row['crossings'] for row in successful) >= total
            and sum(row.get('up_crossings', 0) for row in successful) >= up
            and sum(row.get('down_crossings', 0) for row in successful) >= down)
