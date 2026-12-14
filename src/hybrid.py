"""Translate puzzles to checked IR and solve them with Z3."""
import ast
import json
import keyword
import re

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    def __init__(self, message, trace):
        super().__init__(message)
        self.trace = trace


IR_SCHEMA = {
    "type": "object",
    "required": ["variables", "constraints"],
    "properties": {
        "variables": {
            "type": "object",
            "additionalProperties": {
                "anyOf": [
                    {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                    {"type": "object", "required": ["values"], "additionalProperties": False,
                     "properties": {"values": {"type": "array", "items": {"type": "integer"}, "minItems": 1}}},
                ],
            },
        },
        "constraints": {"type": "array", "items": {"type": "string"}},
        "all_different": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        "objective": {"type": "object", "additionalProperties": {"type": "string"}},
    },
    "additionalProperties": False,
}
SYSTEM = "Compile clues to one compact JSON object. No commentary or solving."
IR_SPEC = """IR keys: variables, constraints, optional all_different, optional objective.
Domains: inclusive [lo,hi] or {"values":[integers]}. Constraints use integer scalar identifiers,
== != < <= > >= + - * // % and or not abs(). Equality is ==, never =. No indexing, strings,
ternaries or prose. Boolean expressions are 1/0 in arithmetic. Objective only if requested:
{"maximize":"expression"} or {"minimize":"expression"}."""
FORMALIZER_PROMPT = """Puzzle:
{text}

{spec}
{layout}
Encode each clue once; stop after the last clue and close the JSON. For matching categories,
a named value is one scalar position. Same position means a match, e.g. blue == cedar;
adjacent means abs(blue-cedar) == 1. Put each bijective category in one all_different group.
A speaker coded 1 for truthful and 0 for lying equals their entire Boolean statement.
Preserve directions and offsets, e.g. left position x and right position y two apart: y-x == 2.
Small example: two separate slots hold an oak item and a blue item, with oak before blue:
{{"variables":{{"oak":[1,2],"blue":[1,2]}},"all_different":[["oak","blue"]],"constraints":["oak < blue"]}}
{feedback}"""


def formalize(problem, feedback=None):
    correction = f"Rejected: {feedback}\nReturn a complete corrected object." if feedback else ""
    bindings, layout = answer_bindings(problem.get("answer_format", ""))
    schema = IR_SCHEMA
    if bindings:
        domain = IR_SCHEMA["properties"]["variables"]["additionalProperties"]
        variables = {"type": "object", "properties": dict.fromkeys(bindings, domain),
                     "required": list(bindings), "additionalProperties": False}
        schema = {**IR_SCHEMA, "properties": {**IR_SCHEMA["properties"], "variables": variables}}
    prompt = FORMALIZER_PROMPT.format(spec=IR_SPEC, text=problem["text"], layout=layout, feedback=correction)
    return llm.ask_json(prompt, schema, system=SYSTEM)


def validate_ir(ir):
    if not isinstance(ir, dict):
        return ["IR must be a JSON object"]
    errors = [f"unknown field: {key}" for key in ir.keys() - IR_SCHEMA["properties"].keys()]
    variables = ir.get("variables")
    if not isinstance(variables, dict) or not variables:
        return errors + ["variables must be a non-empty object"]
    for name, domain in variables.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) or keyword.iskeyword(name):
            errors.append(f"invalid variable identifier: {name!r}")
        if isinstance(domain, list):
            valid = len(domain) == 2 and all(type(x) is int for x in domain) and domain[0] <= domain[1]
        elif isinstance(domain, dict) and domain.keys() == {"values"}:
            values = domain["values"]
            valid = isinstance(values, list) and bool(values) and all(type(x) is int for x in values)
        else:
            valid = False
        if not valid:
            errors.append(f"{name}: expected an ascending integer interval or a non-empty integer values list")

    groups = ir.get("all_different", [])
    if not isinstance(groups, list):
        errors.append("all_different must be an array")
    else:
        for i, group in enumerate(groups):
            if not isinstance(group, list) or not group or not all(isinstance(name, str) for name in group):
                errors.append(f"all_different[{i}] must be a non-empty array of names")
                continue
            if len(set(group)) != len(group):
                errors.append(f"all_different[{i}] repeats a name")
            for name in set(group) - variables.keys():
                errors.append(f"all_different[{i}]: unknown variable {name}")

    expressions = []
    constraints = ir.get("constraints", [])
    if not isinstance(constraints, list):
        errors.append("constraints must be an array")
    else:
        expressions.extend((f"constraints[{i}]", expression) for i, expression in enumerate(constraints))
    if "objective" in ir:
        objective = ir["objective"]
        if not isinstance(objective, dict) or len(objective) != 1 or not objective.keys() <= {"minimize", "maximize"}:
            errors.append("objective must contain exactly one minimize or maximize expression")
        else:
            expressions.extend((f"objective.{key}", expression) for key, expression in objective.items())
    _, _, convert = ir_solver.build({"variables": {str(name): [0, 0] for name in variables}})
    for location, expression in expressions:
        try:
            if not isinstance(expression, str) or not expression.strip():
                raise ValueError("expected a non-empty expression string")
            if re.search(r"(?<![<>=!])=(?!=)", expression):
                raise ValueError("use == for equality; single = is not an IR operator")
            convert(ast.parse(expression.strip(), mode="eval"))
        except (ValueError, SyntaxError, RecursionError, ir_solver.z3.Z3Exception) as exc:
            errors.append(f"{location}: {exc}")
    return errors


def run_solver(ir):
    return ir_solver.solve(ir, limit=2)


def expected_shape(answer_format):
    nested = re.search(r'whose keys are (.*?) and whose values are objects with the keys (.*?)(?:\.|$)', answer_format)
    if nested:
        return tuple(re.findall(r'"([^"]+)"', part) for part in nested.groups())
    flat = re.search(r'maps each of (.*?) to (.+)', answer_format)
    if flat:
        return re.findall(r'"([^"]+)"', flat[1]), None
    return None


def integer_positions(answer_format):
    return bool(re.search(r"position[^.()]*\(integer\b", answer_format))


def check_solution(solution, answer_format):
    if not isinstance(solution, dict) or not solution:
        raise ValueError("solution must be a non-empty object for a satisfiable task")
    shape = expected_shape(answer_format)
    if not shape:
        return
    keys, fields = shape
    if set(solution) != set(keys):
        raise ValueError(f"solution keys must be {keys}")
    if fields is not None:
        for key, row in solution.items():
            if not isinstance(row, dict) or set(row) != set(fields):
                raise ValueError(f"solution[{key!r}] must contain {fields}")
        for field in fields:
            match = re.search(rf'(?:[—;]\s*){re.escape(field)}:([^;]+)', answer_format)
            allowed = re.findall(r'"([^"]+)"', match[1]) if match else []
            if allowed and any(row[field] not in allowed for row in solution.values()):
                raise ValueError(f"solution field {field!r} contains a value outside the requested list")
    elif integer_positions(answer_format):
        if not all(type(value) is int for value in solution.values()):
            raise ValueError("positions must be integers")
    else:
        choices = re.search(r'to "([^"]+)" or "([^"]+)"', answer_format)
        if choices and any(value not in choices.groups() for value in solution.values()):
            raise ValueError("solution contains a value outside the requested choices")


def label_choices(answer_format):
    match = re.search(r'to "([^"]+)" or "([^"]+)"', answer_format)
    return match.groups() if match else ()


def grid_labels(answer_format, fields):
    groups = {}
    for field in fields:
        match = re.search(rf'(?:[—;]\s*){re.escape(field)}:([^;]+)', answer_format)
        if not match:
            return {}
        groups[field] = re.findall(r'"([^"]+)"', match[1])
    return groups


def identifier(label):
    return re.sub(r"[^a-z0-9_]", "_", label.casefold())


def answer_bindings(answer_format):
    shape = expected_shape(answer_format)
    if not shape:
        return [], ""
    keys, fields = shape
    if fields is None:
        mode = ""
        if integer_positions(answer_format):
            mode = "Values are positions."
        elif choices := label_choices(answer_format):
            mode = f"Use domain [0,1]: 1 means {choices[0]}, 0 means {choices[1]}."
        bindings = [identifier(key) for key in keys] if mode else []
        layout = f"Use these exact scalar names: {', '.join(bindings)}. {mode}"
    else:
        groups = grid_labels(answer_format, fields)
        if not groups or not all(len(group) == len(keys) for group in groups.values()):
            return [], ""
        named = {field: [identifier(label) for label in labels] for field, labels in groups.items()}
        bindings = [name for group in named.values() for name in group]
        layout = f"Use these exact scalar position names by category: {json.dumps(named)}. Positions: {', '.join(keys)}."
    if len(set(bindings)) != len(bindings) or any(
        not re.fullmatch(r"[a-z_][a-z0-9_]*", name) or keyword.iskeyword(name) for name in bindings
    ):
        return [], ""
    return bindings, layout if bindings else ""


def present(problem, ir, result, trace):
    status = result["status"]
    if status == "none":
        return Answer(status=status).model_dump()
    answer_format = problem["answer_format"]
    assignment = result["solutions"][0]
    names = {name.casefold(): value for name, value in assignment.items()}
    shape = expected_shape(answer_format)
    if not shape or len(names) != len(assignment):
        raise ValueError("solution keys cannot be mapped unambiguously")
    keys, fields = shape
    if fields is not None:
        groups = grid_labels(answer_format, fields)
        if not groups or any(identifier(label) not in names for labels in groups.values() for label in labels):
            raise ValueError("solution keys cannot be mapped to all grid labels")
        solution = {key: {} for key in keys}
        for field, labels in groups.items():
            for label in labels:
                position = str(names[identifier(label)])
                if position not in solution or field in solution[position]:
                    raise ValueError(f"{field} is not a bijection over the requested positions")
                solution[position][field] = label
    else:
        if not all(identifier(key) in names for key in keys):
            raise ValueError("solution keys do not match the solver assignment")
        solution = {key: names[identifier(key)] for key in keys}
        if choices := label_choices(answer_format):
            if any(value not in (0, 1) for value in solution.values()):
                raise ValueError("binary answer requires a 0/1 assignment")
            solution = {key: choices[1-value] for key, value in solution.items()}
        elif not integer_positions(answer_format):
            raise ValueError("unsupported scalar answer format")
    check_solution(solution, answer_format)
    trace["presentation"] = {"mode": "direct"}
    return Answer(status=status, solution=solution, objective=result.get("objective")).model_dump()


def solve(problem):
    trace = {"attempts": []}
    errors = []
    for _ in range(2):
        try:
            ir, raw = formalize(problem, "\n".join(errors[:5]) or None)
            errors = validate_ir(ir)
        except llm.LLMError as exc:
            ir, raw, errors = None, exc.raw, [str(exc)]
        trace["attempts"].append({"ir": ir, "raw": raw, "errors": errors})
        if not errors:
            break
    if errors:
        raise HybridError("invalid IR: " + "; ".join(errors), trace)
    try:
        result = run_solver(ir)
        trace["solver"] = {"status": result["status"], "n_solutions": len(result["solutions"]),
                           "objective": result.get("objective"),
                           "first_solution": next(iter(result["solutions"]), None)}
    except (ValueError, ir_solver.z3.Z3Exception) as exc:
        raise HybridError(f"Z3 failed: {exc}", trace) from exc
    try:
        answer = present(problem, ir, result, trace)
    except ValueError as exc:
        trace["presentation"] = {"mode": "direct", "error": str(exc)}
        raise HybridError(f"presentation failed: {exc}", trace) from exc
    return {"answer": answer, "trace": trace}
