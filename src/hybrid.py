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
SYSTEM = "Translate logic puzzles into integer constraints. Return only the IR JSON object."
IR_SPEC = """Keys:
variables: map ASCII identifiers to an inclusive [low, high] integer interval or {"values":[integers]}.
constraints: list of strings that must all hold; use [] only when no explicit clue needs an expression.
all_different: optional list of groups of declared names, distinct within each group.
objective: omit unless optimizing; then give exactly one of "minimize" or "maximize", with an expression.
Expressions use declared identifiers, integers, + - * // %, == != < <= > >=, and/or/not, abs(x).
Use == for equality. Comparisons used as numbers count true as 1 and false as 0."""
FORMALIZER_PROMPT = """Encode the original clues, preserving every possible solution. Do not solve.
For a bijection, use a position variable per named value and a distinctness group per category.
Keep all names of a distinctness group in ONE list, not separate singleton lists.
Turn every relational clue into an explicit constraint. Use consistent position numbering.
Adjacent positions differ by one. Never add an objective to an ordinary feasibility puzzle.
A 0/1 speaker variable can equal the truth of that speaker's whole statement.
Do not invent clues, fix guessed solutions or add free helper variables. Keep identifiers recognizable.

{spec}

Example: Lockers 1 and 2 hold one camera and one radio, with the radio to the right.
{{"variables":{{"camera":[1,2],"radio":[1,2]}},"all_different":[["camera","radio"]],"constraints":["radio > camera"]}}

Puzzle:
{text}
{feedback}"""


def formalize(problem, feedback=None):
    correction = f"\nRejected attempt. Regenerate the full IR and correct:\n{feedback}" if feedback else ""
    prompt = FORMALIZER_PROMPT.format(spec=IR_SPEC, text=problem["text"], feedback=correction)
    return llm.ask_json(prompt, IR_SCHEMA, system=SYSTEM)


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
            convert(ast.parse(expression, mode="eval"))
        except (ValueError, SyntaxError, RecursionError, ir_solver.z3.Z3Exception) as exc:
            errors.append(f"{location}: {exc}")
    return errors


def run_solver(ir):
    return ir_solver.solve(ir, limit=2)


PRESENT_PROMPT = """Translate the solver assignment into the requested solution object.
Do not solve the puzzle again or change the values assigned by the solver.

Puzzle:
{text}
Encoding:
{ir}
Solver assignment:
{assignment}
Required format:
{answer_format}"""

SOLUTION_SCHEMA = {
    "type": "object", "required": ["solution"],
    "properties": {"solution": {"type": "object"}}, "additionalProperties": False,
}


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


def present(problem, ir, result, trace):
    status = result["status"]
    if status == "none":
        return Answer(status=status).model_dump()
    answer_format = problem["answer_format"]
    assignment = result["solutions"][0]
    shape = expected_shape(answer_format)
    names = {name.casefold(): value for name, value in assignment.items()}
    if (shape and shape[1] is None and integer_positions(answer_format)
            and len(names) == len(assignment) and all(name.casefold() in names for name in shape[0])):
        solution = {name: names[name.casefold()] for name in shape[0]}
        trace["presentation"] = {"mode": "direct"}
    else:
        prompt = PRESENT_PROMPT.format(text=problem["text"], ir=json.dumps(ir, ensure_ascii=False),
                                       assignment=json.dumps(assignment, ensure_ascii=False),
                                       answer_format=answer_format)
        parsed, raw = llm.ask_json(prompt, SOLUTION_SCHEMA)
        trace["presentation"] = {"mode": "model", "raw": raw}
        if not isinstance(parsed, dict) or parsed.keys() != {"solution"}:
            raise ValueError("presenter must return exactly the solution field")
        solution = parsed["solution"]
    check_solution(solution, answer_format)
    return Answer(status=status, solution=solution, objective=result.get("objective")).model_dump()


def solve(problem):
    trace = {"attempts": []}
    errors = []
    for _ in range(2):
        try:
            ir, raw = formalize(problem, "\n".join(errors) or None)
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
        answer = present(problem, ir, result, trace)
    except llm.LLMError as exc:
        trace["presentation"] = {"mode": "model", "raw": exc.raw}
        raise HybridError(f"presentation failed: {exc}", trace) from exc
    except (ValueError, ir_solver.z3.Z3Exception) as exc:
        raise HybridError(f"solver or presentation rejected the result: {exc}", trace) from exc
    return {"answer": answer, "trace": trace}
