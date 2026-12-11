from dataclasses import dataclass
import re


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    sampling_rate: int
    channels: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...]
    classes: tuple[str, str, str]
    segment_seconds: int = 0
    stride_seconds: int = 0
    max_units: int = 1


def _range(bank: str, first: int, last: int) -> tuple[str, ...]:
    return tuple(f"{bank}{index}" for index in range(first, last + 1))


BRAINLAT = DatasetSpec(
    name="BrainLat",
    sampling_rate=512,
    channels=tuple(channel for bank in "ABCD" for channel in _range(bank, 1, 32)),
    groups=(
        _range("C", 3, 5) + _range("C", 8, 32) + _range("D", 3, 5),
        _range("A", 1, 3) + _range("B", 1, 2) + _range("B", 17, 24)
        + _range("B", 30, 32) + _range("C", 1, 2) + _range("D", 1, 2)
        + _range("D", 11, 21) + _range("D", 27, 28),
        _range("D", 6, 10) + _range("D", 22, 26) + _range("D", 30, 32),
        _range("B", 10, 12) + _range("B", 14, 16) + _range("B", 25, 29)
        + _range("C", 6, 7),
        _range("A", 4, 9) + _range("A", 17, 21) + _range("A", 30, 32)
        + _range("B", 3, 6) + ("B13", "D29"),
        _range("A", 10, 16) + _range("A", 22, 29) + _range("B", 7, 9),
        _range("A", 1, 4) + _range("A", 19, 25) + _range("C", 17, 23),
    ),
    classes=("AD", "bvFTD", "HC"),
)


CAUEEG = DatasetSpec(
    name="CAUEEG",
    sampling_rate=200,
    channels=(
        "Fp1-AVG", "Fp2-AVG", "F3-AVG", "F4-AVG", "C3-AVG", "C4-AVG", "P3-AVG",
        "P4-AVG", "O1-AVG", "O2-AVG", "F7-AVG", "F8-AVG", "T3-AVG", "T4-AVG",
        "T5-AVG", "T6-AVG", "Fz-AVG", "Cz-AVG", "Pz-AVG",
    ),
    groups=(
        ("Fp1-AVG", "Fp2-AVG", "F3-AVG", "F4-AVG", "F7-AVG", "F8-AVG", "Fz-AVG"),
        ("C3-AVG", "C4-AVG", "Cz-AVG"),
        ("P3-AVG", "P4-AVG", "Pz-AVG", "O1-AVG", "O2-AVG"),
        ("T3-AVG", "T5-AVG"),
        ("T4-AVG", "T6-AVG"),
    ),
    classes=("Dementia", "MCI", "Normal"),
    segment_seconds=30,
    stride_seconds=15,
    max_units=8,
)


def _normalize_channel(name: str) -> str:
    name = re.sub(r"[^A-Z0-9]", "", name.strip().upper()).removeprefix("EEG")
    name = re.sub(r"(?:REF|AVG|LE)$", "", name)
    return {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}.get(name, name)


def channel_indices(names: tuple[str, ...], dataset: DatasetSpec) -> list[int]:
    indices = {}
    expected = {_normalize_channel(name) for name in dataset.channels}
    for index, name in enumerate(names):
        normalized = _normalize_channel(name)
        if normalized in expected:
            if normalized in indices:
                raise ValueError(f"Duplicate EEG electrode: {name}")
            indices[normalized] = index
    missing = sorted(expected - indices.keys())
    if missing:
        raise ValueError(f"Missing {dataset.name} electrodes: {', '.join(missing)}")
    return [indices[_normalize_channel(name)] for name in dataset.channels]
