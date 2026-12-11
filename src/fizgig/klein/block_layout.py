"""Torch-free Klein 9B block geometry shared by the UI and model driver."""

N_DOUBLE, N_SINGLE = 8, 24


def picker_groups():
    return tuple((label, tuple((f"{prefix}_{i}", str(i)) for i in range(count)))
                 for label, prefix, count in (("Double", "double", N_DOUBLE), ("Single", "single", N_SINGLE)))
