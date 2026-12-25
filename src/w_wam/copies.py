class CopyLengthError(ValueError):
    pass


def normalize_copy_lengths(copy_lengths, total_rows: int, what: str = "action rows") -> tuple[int, ...]:
    if copy_lengths is None:
        return (int(total_rows),)
    lengths = tuple(int(length) for length in copy_lengths)
    if not lengths:
        raise CopyLengthError("copy_lengths must not be empty (None = one full-length copy)")
    if any(length < 1 for length in lengths):
        raise CopyLengthError(f"every copy length must be >= 1, got {lengths}")
    if sum(lengths) != int(total_rows):
        raise CopyLengthError(
            f"copy_lengths {lengths} sum to {sum(lengths)}, but {what} is {total_rows}"
        )
    return lengths


def resolve_copy_lengths(tau_copies: int, copy_lengths, action_horizon: int) -> tuple[int, ...]:
    horizon = int(action_horizon)
    if horizon < 1:
        raise CopyLengthError(f"action_horizon must be >= 1, got {horizon}")
    if copy_lengths is None:
        count = int(tau_copies)
        if count < 1:
            raise CopyLengthError(f"tau_copies must be >= 1, got {count}")
        return (horizon,) * count
    lengths = tuple(int(length) for length in copy_lengths)
    lengths = normalize_copy_lengths(lengths, sum(lengths), "their own sum")
    if int(tau_copies) not in (1, len(lengths)):
        raise CopyLengthError(
            f"copy_lengths has {len(lengths)} copies but tau_copies={int(tau_copies)}: set tau_copies to 1 (the list defines the count) or to the same number"
        )
    if max(lengths) > horizon:
        raise CopyLengthError(
            f"copy_lengths {lengths} asks for a copy longer than the {horizon} action steps the data provides; a copy is a PREFIX of the chunk, never an extension of it"
        )
    return lengths
