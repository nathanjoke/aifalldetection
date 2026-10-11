"""Training results of the project (given by the author). Static - nothing here is generated or randomized."""

DATASET = {
    "original": {"Fall": 3140, "No_Fall": 3849, "total": 6989},
    "processing": {"successful": 6960, "failed": 29, "training_samples": 6960},
    "labels": {"No_Fall": 3833, "Fall": 3127},
    "split": {"Train": 4872, "Validation": 1044, "Test": 1044},
    "test_labels": {"No_Fall": 575, "Fall": 469},
}

MODEL = {
    "name": "MLP (Multi-Layer Perceptron)",
    "input_features": 60,
    "layers": [128, 64, 32],
    "activation": "ReLU",
    "output": ["No_Fall", "Fall"],
    "params": {
        "Hidden Layers": "128 → 64 → 32", "Activation": "ReLU", "Solver": "Adam", "Learning Rate": "0.001",
        "Batch Size": "64", "Alpha": "0.0005", "Max Iterations": "300", "Early Stopping": "Enabled",
        "Validation Fraction": "0.15",
    },
    "base_features": [
        "torso_angle", "angle_valid", "torso_ratio", "head_up", "angular_velocity", "vertical_velocity",
        "aspect_ratio", "height_ratio", "stillness_energy", "centroid_y", "top_y", "hip_y", "upper_y",
        "truncated", "truncated_top", "bbox_height", "bbox_width", "ref_height",
    ],
    "aggregation": "14 numeric x (mean, std, min, max) + 4 boolean x mean = 60 features",
    "keypoints": ["Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear", "Left Shoulder", "Right Shoulder",
                  "Left Elbow", "Right Elbow", "Left Wrist", "Right Wrist", "Left Hip", "Right Hip",
                  "Left Knee", "Right Knee", "Left Ankle", "Right Ankle"],
}

PERFORMANCE = {
    "models": [
        {"model": "MLP", "accuracy": 96.65, "precision": 96.17, "recall": 96.38, "f1": 96.27, "selected": True},
        {"model": "Random Forest", "accuracy": 96.36, "precision": 96.75, "recall": 95.10, "f1": 95.91},
        {"model": "SVM", "accuracy": 95.21, "precision": 96.45, "recall": 92.75, "f1": 94.57},
        {"model": "Logistic Regression", "accuracy": 93.97, "precision": 93.19, "recall": 93.39, "f1": 93.29},
    ],
    # rows = actual [No_Fall, Fall], cols = predicted [No_Fall, Fall]
    "confusion_matrix": {"labels": ["No_Fall", "Fall"], "matrix": [[557, 18], [17, 452]]},
}
