def checked_generate(llm, prompts: list[str], sampling):
    """Validate the whole batch before scoring or flattening prompt groups."""
    group_size = sampling.n
    if group_size < 1:
        raise ValueError("Requested completions per prompt must be positive")
    outputs = llm.generate(prompts, sampling)
    if len(outputs) != len(prompts):
        raise ValueError(f"Generation expected {len(prompts)} prompt results, got {len(outputs)}")
    # An equal total can hide a short group followed by an oversized group.
    for i, result in enumerate(outputs):
        if len(result.outputs) != group_size:
            raise ValueError(
                f"Prompt {i}: expected {group_size} completions, got {len(result.outputs)}"
            )
    return outputs
