"""Predict whether a fruit is an apple or an orange from two measurements."""

from math import dist

# Each example contains (weight in grams, diameter in centimeters) and a label.
training_data = [
    ((145, 6.8), "apple"),
    ((155, 7.0), "apple"),
    ((165, 7.2), "apple"),
    ((190, 7.5), "orange"),
    ((205, 7.8), "orange"),
    ((220, 8.1), "orange"),
]


def predict(weight, diameter):
    """Find the closest labeled example using scaled measurements."""
    measurements = (weight / 100, diameter)

    def distance_to_example(example):
        (example_weight, example_diameter), _ = example
        return dist(measurements, (example_weight / 100, example_diameter))

    _, label = min(training_data, key=distance_to_example)
    return label


if __name__ == "__main__":
    for weight, diameter in [(150, 6.9), (210, 7.9)]:
        print(f"{weight} g, {diameter} cm -> {predict(weight, diameter)}")
