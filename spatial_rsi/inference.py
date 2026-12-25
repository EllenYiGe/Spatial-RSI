from spatial_rsi.geometric_feedback import valid


def select_answer(current_answer, current_tools, default_answer, default_tools, geometric_tools):
    for tools in (current_tools, default_tools, geometric_tools):
        if isinstance(tools, str):
            raise TypeError(f"tools are given as a collection of tool names, got the string {tools!r}")
    geometric_tools = set(geometric_tools)
    current_measured = valid(current_answer) and bool(set(current_tools) & geometric_tools)
    default_measured = valid(default_answer) and bool(set(default_tools) & geometric_tools)
    if not valid(current_answer):
        return default_answer if valid(default_answer) else None
    if default_measured and not current_measured:
        return default_answer
    return current_answer
