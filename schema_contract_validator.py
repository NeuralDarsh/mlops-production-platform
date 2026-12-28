# MLOps Governance & Data Integrity: BACKWARD/FORWARD/FULL compatibility checks and runtime payload enforcement

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

class CompatibilityMode(Enum):
    BACKWARD = "BACKWARD"  
    FORWARD = "FORWARD"    
    FULL = "FULL"        

SAFE_WIDENING: Set[Tuple[str, str]] = {
    ("int", "float"),
}

PYTHON_TYPE_MAP: Dict[str, Tuple[type, ...]] = {
    "int": (int,),
    "float": (int, float),
    "str": (str,),
    "bool": (bool,),
    "list": (list,),
    "dict": (dict,),
}

@dataclass
class FieldSpec:
    """Defines a single column/field inside an MLOps data contract."""
    name: str
    dtype: str
    required: bool = True
    nullable: bool = False
    has_default: bool = False
    default: Any = None

class SchemaContract:
    """Represents a versioned schema contract for a feature table or inference API."""
    def __init__(self, name: str, version: str, fields: List[FieldSpec]):
        if not fields:
            raise ValueError("Schema contract must define at least one field.")
        self.name = name
        self.version = version
        self.fields: Dict[str, FieldSpec] = {f.name: f for f in fields}

    def validate_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Validates a live JSON-like record against this schema contract."""
        errors: List[str] = []

        for fname, spec in self.fields.items():
            if fname not in payload:
                if spec.required and not spec.has_default:
                    errors.append(f"Missing required field '{fname}'.")
                continue

            val = payload[fname]
            if val is None:
                if not spec.nullable:
                    errors.append(f"Field '{fname}' cannot be null.")
                continue

            if spec.dtype in ("int", "float") and isinstance(val, bool):
                errors.append(f"Field '{fname}' expected '{spec.dtype}', got 'bool'.")
                continue

            expected_types = PYTHON_TYPE_MAP.get(spec.dtype)
            if expected_types is None:
                errors.append(f"Unsupported schema type '{spec.dtype}' on field '{fname}'.")
            elif not isinstance(val, expected_types):
                errors.append(
                    f"Field '{fname}' expected '{spec.dtype}', got '{type(val).__name__}'."
                )

        return {
            "schema": f"{self.name}@{self.version}",
            "valid": len(errors) == 0,
            "errors": errors,
        }

class SchemaCompatibilityValidator:
    """
    Checks whether evolving from old_schema -> new_schema satisfies the configured
    compatibility mode (BACKWARD, FORWARD, or FULL).
    """
    @staticmethod
    def check_evolution(
        old_schema: SchemaContract,
        new_schema: SchemaContract,
        mode: CompatibilityMode = CompatibilityMode.FULL
    ) -> Dict[str, Any]:
        backward_violations: List[str] = []
        forward_violations: List[str] = []

        old_fields = old_schema.fields
        new_fields = new_schema.fields

        for fname, old_spec in old_fields.items():
            if fname not in new_fields:
                if old_spec.required and not old_spec.has_default:
                    forward_violations.append(
                        f"FORWARD_BREAK: Removed required field '{fname}' (no default in old schema)."
                    )

        for fname, new_spec in new_fields.items():
            if fname not in old_fields:
                if new_spec.required and not new_spec.has_default:
                    backward_violations.append(
                        f"BACKWARD_BREAK: Added required field '{fname}' without default."
                    )

        for fname in set(old_fields.keys()) & set(new_fields.keys()):
            o = old_fields[fname]
            n = new_fields[fname]

            if o.dtype != n.dtype:
                if (o.dtype, n.dtype) in SAFE_WIDENING:
                    forward_violations.append(
                        f"FORWARD_BREAK: Widened '{fname}' from '{o.dtype}' to '{n.dtype}'."
                    )
                else:
                    backward_violations.append(
                        f"BACKWARD_BREAK: Incompatible type change on '{fname}' ({o.dtype} -> {n.dtype})."
                    )
                    forward_violations.append(
                        f"FORWARD_BREAK: Incompatible type change on '{fname}' ({o.dtype} -> {n.dtype})."
                    )
            if o.nullable and not n.nullable:
                backward_violations.append(
                    f"BACKWARD_BREAK: Tightened nullability on '{fname}' (nullable -> non-nullable)."
                )
            if not o.nullable and n.nullable:
                forward_violations.append(
                    f"FORWARD_BREAK: Relaxed nullability on '{fname}' (non-nullable -> nullable)."
                )
            if not o.required and n.required and not n.has_default:
                backward_violations.append(
                    f"BACKWARD_BREAK: Made optional field '{fname}' required without default."
                )

        if mode == CompatibilityMode.BACKWARD:
            active_violations = backward_violations
        elif mode == CompatibilityMode.FORWARD:
            active_violations = forward_violations
        else:
            active_violations = backward_violations + forward_violations

        return {
            "contract": old_schema.name,
            "transition": f"{old_schema.version} -> {new_schema.version}",
            "mode": mode.value,
            "compatible": len(active_violations) == 0,
            "status": "APPROVED" if not active_violations else "REJECTED_BREAKING",
            "violations": active_violations,
        }

if __name__ == "__main__":
    print("--- MLOps Governance: Schema Evolution & Data-Contract Validator ---\n")

    v1_schema = SchemaContract(
        name="fraud_features",
        version="v1.0",
        fields=[
            FieldSpec("user_id", "str", required=True, nullable=False),
            FieldSpec("tx_amount", "int", required=True, nullable=False),
            FieldSpec("country_code", "str", required=False, nullable=True, has_default=True, default="JP"),
        ]
    )

    v1_1_safe = SchemaContract(
        name="fraud_features",
        version="v1.1",
        fields=[
            FieldSpec("user_id", "str", required=True, nullable=False),
            FieldSpec("tx_amount", "int", required=True, nullable=False),
            FieldSpec("country_code", "str", required=False, nullable=True, has_default=True, default="JP"),
            FieldSpec("device_trust_score", "float", required=False, nullable=True, has_default=True, default=0.5),
        ]
    )

    v2_widened = SchemaContract(
        name="fraud_features",
        version="v2.0",
        fields=[
            FieldSpec("user_id", "str", required=True, nullable=False),
            FieldSpec("tx_amount", "float", required=True, nullable=False),
            FieldSpec("country_code", "str", required=False, nullable=True, has_default=True, default="JP"),
        ]
    )

    v3_breaking = SchemaContract(
        name="fraud_features",
        version="v3.0",
        fields=[
            FieldSpec("user_id", "str", required=True, nullable=False),
            FieldSpec("tx_amount", "str", required=True, nullable=False),
            FieldSpec("country_code", "str", required=True, nullable=False),
            FieldSpec("session_ip", "str", required=True, nullable=False),
        ]
    )

    print("Step 1: Checking schema evolution compatibility:")
    print(json.dumps(SchemaCompatibilityValidator.check_evolution(v1_schema, v1_1_safe, CompatibilityMode.FULL), indent=2))
    print(json.dumps(SchemaCompatibilityValidator.check_evolution(v1_schema, v2_widened, CompatibilityMode.BACKWARD), indent=2))
    print(json.dumps(SchemaCompatibilityValidator.check_evolution(v1_schema, v2_widened, CompatibilityMode.FULL), indent=2))
    print(json.dumps(SchemaCompatibilityValidator.check_evolution(v1_schema, v3_breaking, CompatibilityMode.FULL), indent=2))
    print("\nStep 2: Runtime payload validation against v1.0:")
    valid_payload = {"user_id": "u_101", "tx_amount": 4500, "country_code": "JP"}
    bad_payload = {"user_id": "u_102", "tx_amount": True, "country_code": "JP"}
    print("Valid payload  :", json.dumps(v1_schema.validate_payload(valid_payload)))
    print("Invalid payload:", json.dumps(v1_schema.validate_payload(bad_payload)))