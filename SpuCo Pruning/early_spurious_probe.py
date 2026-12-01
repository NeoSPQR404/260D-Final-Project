"""Train short MNIST runs and record controlled-probe logits."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.cm as cm
if not hasattr(cm, "get_cmap"):
    cm.get_cmap = matplotlib.colormaps.get_cmap
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

PRUNING_DIR = Path(__file__).resolve().parent
CLASS_NAMES = ("0/1", "2/3", "4/5", "6/7", "8/9")
PROBE_NAMES = (
    "Red background + class 0",
    "Red square only",
    "Class 0, cue replaced with gray",
    "Grayscale class 0",
    "Class 0 on white",
)
COLORED_MNIST_PROBE_NAMES = (
    "Red digit + class 0",
    "Red color only",
    "Digit 0 only",
    "Digit 0 in yellow",
    "Digit 0 in green",
)
COLORED_MNIST_PALETTE = torch.tensor(
    (
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
    ),
    dtype=torch.float32,
)


class ProbeLeNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ProbeAlexNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=11, stride=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(96),
            nn.Conv2d(96, 256, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = F.interpolate(x, size=(227, 227), mode="bilinear", align_corners=False)
        return self.classifier(self.features(x))


MODEL_FACTORIES = {"lenet": ProbeLeNet, "alexnet": ProbeAlexNet}


def _float_images(images):
    images = torch.as_tensor(images).float()
    if images.numel() and images.max().item() > 1:
        images = images.div(255.0)
    return images


def make_colored_mnist_split(raw_dataset, correlation, seed):
    if not 0.0 <= correlation <= 1.0:
        raise ValueError(f"Correlation must be in [0, 1], got {correlation}.")

    raw_digits = torch.as_tensor(raw_dataset.targets, dtype=torch.long)
    labels = raw_digits // 2
    spurious = torch.empty_like(labels)
    generator = torch.Generator().manual_seed(seed)

    for class_id in range(5):
        class_indices = torch.where(labels == class_id)[0]
        shuffled = class_indices[torch.randperm(len(class_indices), generator=generator)]
        majority_count = round(correlation * len(class_indices))
        spurious[shuffled[:majority_count]] = class_id

        minority_indices = shuffled[majority_count:]
        if len(minority_indices):
            other_colors = torch.tensor(
                [color for color in range(5) if color != class_id],
                dtype=torch.long,
            )
            choices = torch.randint(
                len(other_colors), (len(minority_indices),), generator=generator
            )
            spurious[minority_indices] = other_colors[choices]

    raw_images = torch.as_tensor(raw_dataset.data)
    colorized_images = torch.empty(
        (len(raw_digits), 3, 28, 28), dtype=torch.uint8
    )
    for start in range(0, len(raw_digits), 2048):
        stop = min(start + 2048, len(raw_digits))
        grayscale = raw_images[start:stop].float().unsqueeze(1).div(255.0)
        rgb = grayscale * COLORED_MNIST_PALETTE[
            spurious[start:stop], :, None, None
        ]
        colorized_images[start:stop] = (rgb * 255).round().to(torch.uint8)

    return {
        "X": colorized_images,
        "y": labels,
        "s": spurious,
        "digit": raw_digits,
        "palette": COLORED_MNIST_PALETTE,
    }


def _split_tensors(dataset):
    if isinstance(dataset, dict):
        images, labels, spurious = dataset["X"], dataset["y"], dataset["s"]
    else:
        images = torch.stack(list(dataset.data.X))
        labels = dataset.data.labels
        spurious = dataset.spurious
    split = {
        "X": _float_images(images),
        "y": torch.as_tensor(labels, dtype=torch.long),
        "s": torch.as_tensor(spurious, dtype=torch.long),
    }
    if isinstance(dataset, dict) and "digit" in dataset:
        split["digit"] = torch.as_tensor(dataset["digit"], dtype=torch.long)
    if isinstance(dataset, dict) and "palette" in dataset:
        split["palette"] = _float_images(dataset["palette"])
    return split


def build_probes(test):
    """Build 28x28 class-0 probes for SpuCoMNIST or ColoredMNIST."""
    split = _split_tensors(test)
    matches = torch.where((split["y"] == 0) & (split["s"] == 0))[0]
    if "digit" in split:
        matches = matches[split["digit"][matches] == 0]
    if len(matches) == 0:
        raise ValueError("The test split has no red class-0 example for the probes.")

    source_index = int(matches[0])
    source = split["X"][source_index]
    if tuple(source.shape) != (3, 28, 28):
        raise ValueError(f"Expected a 3x28x28 image, got {tuple(source.shape)}.")
    red_mask = (source[0] - torch.maximum(source[1], source[2])) > 0.05
    if not torch.any(red_mask):
        raise ValueError("Could not identify red pixels in the selected probe example.")
    red_rgb = source[:, red_mask].median(dim=1).values

    if "digit" in split:
        grayscale_digit = source.max(dim=0).values
        digit_only = grayscale_digit.unsqueeze(0).expand_as(source).clone()
        palette = split["palette"]
        if palette.shape != (5, 3):
            raise ValueError(f"Expected a 5x3 color palette, got {tuple(palette.shape)}.")
        red_square = palette[0, :, None, None].expand_as(source).clone()
        yellow_digit = (
            grayscale_digit.unsqueeze(0) * palette[1, :, None, None]
        ).clamp(0, 1)
        green_digit = (
            grayscale_digit.unsqueeze(0) * palette[2, :, None, None]
        ).clamp(0, 1)
        probes = torch.stack(
            (source, red_square, digit_only, yellow_digit, green_digit)
        )
        probe_names = COLORED_MNIST_PROBE_NAMES
    else:
        gray_background = source.clone()
        gray_background[:, red_mask] = 0.5
        white_background = source.clone()
        white_background[:, red_mask] = 1.0
        luminance = (
            0.2989 * source[0] + 0.5870 * source[1] + 0.1140 * source[2]
        ).unsqueeze(0).expand_as(source).clone()
        red_square = red_rgb[:, None, None].expand_as(source).clone()
        probes = torch.stack(
            (source, red_square, gray_background, luminance, white_background)
        )
        probe_names = PROBE_NAMES
    metadata = {
        "source_test_index": source_index,
        "source_group_label": int(split["y"][source_index]),
        "source_spurious_colour": int(split["s"][source_index]),
        "red_rgb": [round(float(value), 6) for value in red_rgb],
        "red_pixel_count": int(red_mask.sum()),
        "image_shape_chw": list(source.shape),
        "probe_names": list(probe_names),
    }
    if "digit" in split:
        metadata["source_digit"] = int(split["digit"][source_index])
    return probes, metadata, probe_names


@torch.no_grad()
def dataset_mean_logits(model, images, device, model_name, batch_size, global_step):
    was_training = model.training
    model.eval()
    summed_logits = None
    example_count = 0
    for start in range(0, len(images), batch_size):
        batch_logits = model(images[start:start + batch_size].to(device)).cpu()
        if not torch.isfinite(batch_logits).all():
            raise FloatingPointError(
                f"{model_name} produced non-finite test logits at optimizer "
                f"step {global_step}."
            )
        batch_sum = batch_logits.sum(dim=0)
        summed_logits = batch_sum if summed_logits is None else summed_logits + batch_sum
        example_count += len(batch_logits)
    model.train(was_training)
    if example_count == 0:
        raise ValueError("Cannot center probe logits using an empty test split.")
    assert summed_logits is not None
    return summed_logits / example_count


@torch.no_grad()
def record_probe_logits(model, probes, device, model_name, epoch, step_in_epoch,
                        steps_per_epoch, global_step, interval_loss,
                        mean_logits, probe_names=PROBE_NAMES):
    model.eval()
    logits = model(probes.to(device)).cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError(
            f"{model_name} produced non-finite logits at optimizer step {global_step}."
        )
    # Center every probe using the same full-test-set mean to remove shared output bias.
    centered_logits = logits - mean_logits.unsqueeze(0)
    centered_cosines = F.cosine_similarity(
        centered_logits, centered_logits[0].unsqueeze(0), dim=1, eps=1e-8
    )
    # Map centered cosine from [-1, 1] to [0, 1] for the reported similarity score.
    normalized_similarities = ((centered_cosines + 1.0) / 2.0).clamp(0.0, 1.0)
    rows = []
    for probe_index, probe_name in enumerate(probe_names):
        row = {
            "model": model_name,
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "steps_per_epoch": steps_per_epoch,
            "epoch_fraction": round(step_in_epoch / steps_per_epoch, 6),
            "global_step": global_step,
            "probe": probe_name,
            "train_loss": interval_loss,
            "normalized_centered_cosine_similarity_to_red_zero": float(
                normalized_similarities[probe_index]
            ),
        }
        row.update(
            {f"logit_{i}": float(value) for i, value in enumerate(logits[probe_index])}
        )
        rows.append(row)
    model.train()
    return rows


@torch.no_grad()
def collect_class_group_outputs(model, train, device, model_name, epoch,
                                step_in_epoch, steps_per_epoch, batch_size):
    images = _float_images(train["X"])
    labels = torch.as_tensor(train["y"], dtype=torch.long)
    spurious = torch.as_tensor(train["s"], dtype=torch.long)
    indices = torch.where(labels == 0)[0]
    if len(indices) == 0:
        raise ValueError("The training split has no examples in label group 0.")

    model.eval()
    outputs = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        batch_logits = model(images[batch_indices].to(device)).cpu()
        if not torch.isfinite(batch_logits).all():
            raise FloatingPointError(
                f"{model_name} produced non-finite group logits at optimizer "
                f"step {step_in_epoch}."
            )
        outputs.extend(batch_logits)
    model.train()

    rows = []
    for index, logits in zip(indices.tolist(), outputs):
        row = {
            "model": model_name,
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "steps_per_epoch": steps_per_epoch,
            "epoch_fraction": round(step_in_epoch / steps_per_epoch, 6),
            "label": int(labels[index]),
            "spurious_group": int(spurious[index]),
        }
        row.update({f"logit_{i}": float(value) for i, value in enumerate(logits)})
        rows.append(row)
    return rows


def train_and_probe(model_factory, model_name, train, test, probes, device, epochs=3,
                    batch_size=64, lr=0.01, alexnet_lr=0.001, seed=0,
                    probe_names=PROBE_NAMES, max_grad_norm=1.0):
    torch.manual_seed(seed)
    model = model_factory().to(device)
    if model_name == "alexnet":
        optimizer = torch.optim.Adam(model.parameters(), lr=alexnet_lr)
    else:
        optimizer = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
        )
    train_images = _float_images(train["X"])
    test_images = _float_images(test["X"])
    train_labels = torch.as_tensor(train["y"], dtype=torch.long)
    num_examples = len(train_labels)
    steps_per_epoch = math.ceil(num_examples / batch_size)
    rng = torch.Generator().manual_seed(seed)
    rows = []
    group_output_rows = []
    global_step = 0

    # Record initial (untrained) checkpoint at global_step = 0
    model.eval()
    init_loss_sum = 0.0
    with torch.no_grad():
        for start in range(0, num_examples, batch_size):
            images = train_images[start:start + batch_size].to(device)
            labels = train_labels[start:start + batch_size].to(device)
            init_loss_sum += F.cross_entropy(model(images), labels, reduction="sum").item()
    init_loss = init_loss_sum / num_examples

    mean_logits = dataset_mean_logits(
        model, test_images, device, model_name, batch_size, global_step=0
    )
    rows.extend(
        record_probe_logits(
            model, probes, device, model_name, epoch=1, step_in_epoch=0,
            steps_per_epoch=steps_per_epoch, global_step=0,
            interval_loss=init_loss, mean_logits=mean_logits,
            probe_names=probe_names,
        )
    )

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(num_examples, generator=rng)
        checkpoint_steps = {
            math.ceil(fraction * steps_per_epoch / 5) for fraction in range(1, 6)
        }
        interval_loss_sum = 0.0
        interval_examples = 0
        for step_in_epoch, start in enumerate(range(0, num_examples, batch_size), start=1):
            indices = order[start:start + batch_size]
            images = train_images[indices].to(device)
            labels = train_labels[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{model_name} produced non-finite loss at optimizer step "
                    f"{global_step + 1}."
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            global_step += 1
            interval_loss_sum += loss.item() * len(labels)
            interval_examples += len(labels)
            if step_in_epoch in checkpoint_steps:
                interval_loss = interval_loss_sum / interval_examples
                # The shared offset changes during training, so recompute it per checkpoint.
                mean_logits = dataset_mean_logits(
                    model, test_images, device, model_name, batch_size, global_step
                )
                rows.extend(
                    record_probe_logits(
                        model, probes, device, model_name, epoch, step_in_epoch,
                        steps_per_epoch, global_step, interval_loss, mean_logits,
                        probe_names,
                    )
                )
                if epoch == 1 and step_in_epoch == math.ceil(0.8 * steps_per_epoch):
                    group_output_rows = collect_class_group_outputs(
                        model, train, device, model_name, epoch, step_in_epoch,
                        steps_per_epoch, batch_size,
                    )
                interval_loss_sum = 0.0
                interval_examples = 0
        print(f"{model_name} epoch {epoch}/{epochs}: step {global_step}", flush=True)
    return rows, group_output_rows, model


@torch.no_grad()
def evaluate_group_accuracies(model, test, device, model_name, batch_size):
    images = _float_images(test["X"])
    labels = torch.as_tensor(test["y"], dtype=torch.long)
    spurious = torch.as_tensor(test["s"], dtype=torch.long)
    correct_by_group = {}
    count_by_group = {}

    model.eval()
    for start in range(0, len(labels), batch_size):
        stop = min(start + batch_size, len(labels))
        logits = model(images[start:stop].to(device)).cpu()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                f"{model_name} produced non-finite test logits."
            )
        predictions = logits.argmax(dim=1)
        for label, group, prediction in zip(
            labels[start:stop].tolist(),
            spurious[start:stop].tolist(),
            predictions.tolist(),
        ):
            key = (label, group)
            count_by_group[key] = count_by_group.get(key, 0) + 1
            correct_by_group[key] = correct_by_group.get(key, 0) + int(
                prediction == label
            )

    class_groups = sorted(torch.unique(labels).tolist())
    spurious_groups = sorted(torch.unique(spurious).tolist())
    if class_groups != spurious_groups:
        raise ValueError(
            "Test class and spurious group IDs must define the same square grid."
        )
    expected_groups = {
        (label, group)
        for label in class_groups
        for group in spurious_groups
    }
    if set(count_by_group) != expected_groups:
        missing_groups = sorted(expected_groups - set(count_by_group))
        raise ValueError(
            f"Test data is missing class/spurious groups: {missing_groups}."
        )

    group_rows = []
    for label, group in sorted(expected_groups):
        accuracy = correct_by_group[(label, group)] / count_by_group[(label, group)]
        group_rows.append(
            {
                "model": model_name,
                "label": label,
                "spurious_group": group,
                "count": count_by_group[(label, group)],
                "accuracy": accuracy,
                "is_minority": label != group,
            }
        )

    worst_group = min(group_rows, key=lambda row: row["accuracy"])
    minority_accuracies = [
        row["accuracy"] for row in group_rows if row["is_minority"]
    ]
    summary = {
        "model": model_name,
        "worst_group_accuracy": worst_group["accuracy"],
        "worst_group_label": worst_group["label"],
        "worst_group_spurious_group": worst_group["spurious_group"],
        "minority_off_diagonal_mean_accuracy": (
            sum(minority_accuracies) / len(minority_accuracies)
        ),
    }
    return group_rows, summary


def write_rows(path, rows):
    if not rows:
        raise ValueError("No probe logits were recorded.")
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_logits(rows, path, models, probe_names=PROBE_NAMES):
    fig, axes = plt.subplots(
        len(models), len(probe_names), figsize=(19, 7.5),
        squeeze=False, sharex=True,
    )
    colors = plt.get_cmap("tab10").colors
    legend_handles = None
    legend_labels = None
    for model_row, model_name in enumerate(models):
        for probe_column, probe_name in enumerate(probe_names):
            axis = axes[model_row][probe_column]
            selected = sorted(
                (row for row in rows
                 if row["model"] == model_name and row["probe"] == probe_name),
                key=lambda row: row["global_step"],
            )
            if not selected:
                raise ValueError(f"No logits found for {model_name} / {probe_name}.")
            for class_index, class_name in enumerate(CLASS_NAMES):
                axis.plot(
                    [row["global_step"] for row in selected],
                    [row[f"logit_{class_index}"] for row in selected],
                    color=colors[class_index], label=class_name,
                )
            if legend_handles is None:
                legend_handles, legend_labels = axis.get_legend_handles_labels()
            axis.set_title(probe_name)
            axis.set_xlabel("Optimizer step")
            axis.grid(alpha=0.25)
            if probe_column == 0:
                axis.set_ylabel(f"{model_name.title()} logit")
    fig.suptitle("Early-training logits on controlled probe inputs")
    fig.legend(
        legend_handles, legend_labels, title="Output class (digit pair)",
        loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=len(CLASS_NAMES),
    )
    fig.tight_layout(rect=(0, 0.11, 1, 0.94), w_pad=1.2, h_pad=1.4)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_loss(rows, path, models, probe_names=PROBE_NAMES):
    fig, axes = plt.subplots(len(models), 1, figsize=(10, 3.2 * len(models)), squeeze=False)
    for model_row, model_name in enumerate(models):
        axis = axes[model_row][0]
        selected = sorted(
            (row for row in rows
             if row["model"] == model_name and row["probe"] == probe_names[0]),
            key=lambda row: row["global_step"],
        )
        if not selected:
            raise ValueError(f"No training losses found for {model_name}.")
        axis.plot(
            [row["global_step"] for row in selected],
            [row["train_loss"] for row in selected],
            marker="o",
        )
        axis.set_title(f"{model_name.title()} training loss")
        axis.set_ylabel("Mean cross-entropy")
        axis.set_xlabel("Optimizer step")
        axis.grid(alpha=0.25)
    fig.suptitle("Training loss by 20%-epoch interval")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_output_similarity(rows, path, models, probe_names=PROBE_NAMES):
    comparison_probes = probe_names[1:]
    fig, axes = plt.subplots(
        len(models), 1, figsize=(11, 3.8 * len(models)), squeeze=False, sharex=True
    )
    colors = plt.get_cmap("tab10").colors
    for model_row, model_name in enumerate(models):
        axis = axes[model_row][0]
        for probe_index, probe_name in enumerate(comparison_probes):
            selected = sorted(
                (row for row in rows
                 if row["model"] == model_name and row["probe"] == probe_name),
                key=lambda row: row["global_step"],
            )
            if not selected:
                raise ValueError(
                    f"No cosine similarities found for {model_name} / {probe_name}."
                )
            axis.plot(
                [row["global_step"] for row in selected],
                [
                    row["normalized_centered_cosine_similarity_to_red_zero"]
                    for row in selected
                ],
                marker="o", color=colors[probe_index], label=probe_name,
            )
        axis.axhline(1.0, color="black", linestyle="--", linewidth=1,
                     label="Red-zero self-similarity")
        axis.set_title(f"{model_name.title()} output similarity")
        axis.set_ylim(0.0, 1.05)
        axis.grid(alpha=0.25)
    axes[-1][0].set_xlabel("Optimizer step")
    fig.text(
        0.025, 0.52, "Normalized centered cosine similarity",
        va="center", rotation="vertical",
    )
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Normalized centered output-logit similarity")
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
        ncol=3, fontsize=8,
    )
    fig.tight_layout(rect=(0.10, 0.14, 1, 0.94), h_pad=1.4)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_paper_probe_similarity(rows, path, models, probe_names=PROBE_NAMES):
    probes = {
        probe_names[1]: "Red color only",
        probe_names[2]: "Digit 0 only",
    }
    line_colors = {probe_names[1]: "#f26b38", probe_names[2]: "#3b82c4"}
    fig, axes = plt.subplots(
        len(models), 1, figsize=(10, 3.8 * len(models)),
        squeeze=False, sharex=True,
    )
    for model_row, model_name in enumerate(models):
        axis = axes[model_row][0]
        for probe_name, label in probes.items():
            selected = sorted(
                (row for row in rows
                 if row["model"] == model_name and row["probe"] == probe_name),
                key=lambda row: row["global_step"],
            )
            if not selected:
                raise ValueError(
                    f"No similarity values found for {model_name} / {probe_name}."
                )
            axis.plot(
                [
                    (row["epoch"] - 1) + row["epoch_fraction"]
                    for row in selected
                ],
                [
                    row["normalized_centered_cosine_similarity_to_red_zero"]
                    for row in selected
                ],
                marker="o", color=line_colors[probe_name], label=label,
            )
        axis.axhline(1.0, color="black", linestyle="--", linewidth=1)
        axis.set_title(f"{model_name.title()} output similarity")
        axis.set_ylim(0.0, 1.05)
        axis.grid(alpha=0.25)
    max_epoch = max(row["epoch"] for row in rows)
    axes[-1][0].set_xticks(
        [step / 5 for step in range(1, max_epoch * 5 + 1)]
    )
    axes[-1][0].set_xlabel("Epoch")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.text(0.025, 0.52, "Normalized centered cosine similarity",
             va="center", rotation="vertical")
    fig.suptitle("Normalized centered red-only vs digit-only probe similarity")
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
        ncol=2, fontsize=9,
    )
    fig.tight_layout(rect=(0.10, 0.12, 1, 0.94), h_pad=1.4)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def spurious_color_palette(train):
    images = _float_images(train["X"])
    spurious = torch.as_tensor(train["s"], dtype=torch.long)
    colors = {}
    for group in torch.unique(spurious, sorted=True).tolist():
        indices = torch.where(spurious == group)[0]
        for index in indices.tolist():
            image = images[index]
            chromatic_mask = (
                image.max(dim=0).values - image.min(dim=0).values
            ) > 0.05
            if torch.any(chromatic_mask):
                color = image[:, chromatic_mask].median(dim=1).values
                colors[group] = tuple(float(value) for value in color.clamp(0, 1))
                break
        if group not in colors:
            raise ValueError(
                f"Could not identify the color for spurious group {group}."
            )
    return colors


def plot_class_group_output_pca(rows, path, models, colors):
    fig, axes = plt.subplots(
        len(models), 1, figsize=(9, 4.5 * len(models)),
        squeeze=False, sharex=False,
    )
    for model_row, model_name in enumerate(models):
        selected = [
            row for row in rows
            if row["model"] == model_name and row["label"] == 0
        ]
        if len(selected) < 2:
            raise ValueError(
                f"Not enough label-0 outputs to plot {model_name} PCA."
            )
        groups = sorted({row["spurious_group"] for row in selected})
        if len(groups) < 2:
            raise ValueError(
                f"Label 0 has fewer than two spurious groups for {model_name}."
            )
        logits = torch.tensor(
            [[row[f"logit_{i}"] for i in range(5)] for row in selected],
            dtype=torch.float32,
        )
        centered = logits - logits.mean(dim=0, keepdim=True)
        _, singular_values, right_vectors = torch.linalg.svd(
            centered, full_matrices=False
        )
        total_variance = singular_values.square().sum()
        if not torch.isfinite(total_variance) or total_variance <= 0:
            raise ValueError(f"{model_name} outputs have no finite PCA variance.")
        coordinates = centered @ right_vectors[:2].T
        explained = singular_values.square()[:2] / total_variance
        checkpoints = {
            (int(row["epoch"]), float(row["epoch_fraction"]))
            for row in selected
        }
        if len(checkpoints) != 1:
            raise ValueError(
                f"{model_name} class-0 outputs come from more than one checkpoint."
            )
        epoch, epoch_fraction = next(iter(checkpoints))
        axis = axes[model_row][0]
        for group in groups:
            indices = [
                index for index, row in enumerate(selected)
                if row["spurious_group"] == group
            ]
            role = "Majority" if group == 0 else "Minority"
            axis.scatter(
                coordinates[indices, 0].tolist(),
                coordinates[indices, 1].tolist(),
                s=12, alpha=0.7, color=colors[group],
                label=f"{role} (color group {group}, n={len(indices)})",
            )
        axis.set_title(
            f"{model_name.title()} class-0 outputs, saved "
            f"{epoch_fraction:.0%} of the way through epoch {epoch}"
        )
        axis.set_xlabel(f"First principal component ({float(explained[0]):.1%})")
        axis.set_ylabel(f"Second principal component ({float(explained[1]):.1%})")
        axis.grid(alpha=0.2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Early-training output clusters for label group 0")
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
        ncol=5, fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.94), h_pad=1.4)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_probe_montage(probes, path, probe_names=PROBE_NAMES):
    fig, axes = plt.subplots(1, len(probe_names), figsize=(13, 3))
    for axis, image, title in zip(axes, probes, probe_names):
        axis.imshow(image.permute(1, 2, 0).clamp(0, 1))
        axis.set_title(title, fontsize=8)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_experiment(trainset, testset, device, output_dir, corr=0.995, seed=0,
                   epochs=3, batch_size=64, lr=0.01, alexnet_lr=0.001,
                   model_factories=None, max_grad_norm=1.0):
    output_dir = Path(output_dir).resolve()
    if output_dir != PRUNING_DIR and PRUNING_DIR not in output_dir.parents:
        raise ValueError(f"Output directory must stay inside {PRUNING_DIR}.")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError(
            f"max_grad_norm must be a finite positive value, got {max_grad_norm}."
        )
    if not model_factories:
        model_factories = MODEL_FACTORIES

    train = _split_tensors(trainset)
    test = _split_tensors(testset)
    probes, probe_metadata, probe_names = build_probes(test)
    colors = spurious_color_palette(train)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "method": "ERM",
        "correlation": corr,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": {"lenet": lr, "alexnet": alexnet_lr},
        "optimizer": {"lenet": "SGD", "alexnet": "Adam"},
        "max_grad_norm": max_grad_norm,
        "cosine_similarity_centering": (
            "mean test logits per checkpoint; map centered cosine from [-1, 1] to [0, 1]"
        ),
        "checkpoint_fractions_per_epoch": 5,
        "group_output_snapshot": {
            "label": 0,
            "epoch": 1,
            "epoch_fraction": 0.8,
            "pca_components": 2,
        },
        "device": str(device),
        "probe_metadata": probe_metadata,
        "probe_names": list(probe_names),
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    save_probe_montage(probes, output_dir / "probes.png", probe_names)

    all_rows = []
    all_group_rows = []
    test_group_summaries = []
    model_names = tuple(model_factories)
    for model_name, model_factory in model_factories.items():
        rows, group_rows, model = train_and_probe(
            model_factory, model_name, train, test, probes, device,
            epochs, batch_size, lr, alexnet_lr, seed, probe_names,
            max_grad_norm,
        )
        test_group_rows, test_group_summary = evaluate_group_accuracies(
            model, test, device, model_name, batch_size
        )
        write_rows(output_dir / f"{model_name}_logits.csv", rows)
        write_rows(output_dir / f"{model_name}_class0_outputs_epoch1_80pct.csv",
                   group_rows)
        write_rows(
            output_dir / f"{model_name}_test_group_accuracies.csv",
            test_group_rows,
        )
        all_rows.extend(rows)
        all_group_rows.extend(group_rows)
        test_group_summaries.append(test_group_summary)
        print(
            f"{model_name}: worst-group accuracy="
            f"{test_group_summary['worst_group_accuracy']:.1%} "
            f"(label={test_group_summary['worst_group_label']}, "
            f"spurious={test_group_summary['worst_group_spurious_group']}), "
            f"mean minority (off-diagonal) accuracy="
            f"{test_group_summary['minority_off_diagonal_mean_accuracy']:.1%}",
            flush=True,
        )
    write_rows(output_dir / "test_group_accuracy_summary.csv", test_group_summaries)
    plot_logits(
        all_rows, output_dir / "probe_logits.png", model_names, probe_names
    )
    plot_training_loss(
        all_rows, output_dir / "training_loss.png", model_names, probe_names
    )
    plot_output_similarity(
        all_rows, output_dir / "output_cosine_similarity.png", model_names,
        probe_names,
    )
    plot_paper_probe_similarity(
        all_rows, output_dir / "paper_probe_similarity.png", model_names,
        probe_names,
    )
    plot_class_group_output_pca(
        all_group_rows, output_dir / "class0_group_output_pca.png",
        model_names, colors,
    )
    print(f"Saved probe outputs to {output_dir}", flush=True)
    return all_rows, output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corr", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--alexnet-lr", type=float, default=0.001)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=PRUNING_DIR / "early_spurious_probe_results")
    args = parser.parse_args()

    from spuco.datasets import SpuCoMNIST, SpuriousFeatureDifficulty
    from spuco.utils import set_seed

    set_seed(args.seed)
    classes = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    dataset_root = PRUNING_DIR / "data" / "mnist"
    trainset = SpuCoMNIST(
        root=str(dataset_root),
        spurious_feature_difficulty=SpuriousFeatureDifficulty.MAGNITUDE_LARGE,
        spurious_correlation_strength=args.corr,
        classes=classes,
        split="train",
        label_noise=0.001,
    )
    trainset.initialize()
    testset = SpuCoMNIST(
        root=str(dataset_root),
        spurious_feature_difficulty=SpuriousFeatureDifficulty.MAGNITUDE_LARGE,
        classes=classes,
        split="test",
    )
    testset.initialize()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_experiment(
        trainset, testset, device, args.out,
        corr=args.corr, seed=args.seed, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr,
        alexnet_lr=args.alexnet_lr,
        max_grad_norm=args.max_grad_norm,
    )


if __name__ == "__main__":
    main()
