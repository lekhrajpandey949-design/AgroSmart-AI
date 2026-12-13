RANGES = {
    "Nitrogen": (0, 140),
    "Phosphorus": (5, 145),
    "Potassium": (5, 205),
    "Temperature": (0, 50),
    "Humidity": (0, 100),
    "pH_Value": (3, 10),
    "Rainfall": (0, 400),
}


def validate_inputs(inputs: dict) -> list:
    errors = []
    for name, (lo, hi) in RANGES.items():
        if name not in inputs or inputs[name] is None:
            errors.append(f"{name} is missing")
            continue
        try:
            value = float(inputs[name])
        except (TypeError, ValueError):
            errors.append(f"{name} must be a number")
            continue
        if not lo <= value <= hi:
            errors.append(f"{name} must be between {lo} and {hi}")
    return errors