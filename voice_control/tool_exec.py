"""Needle function-calling: plan tool calls, validate them, run tool handlers.

Planning and execution are separate so the dialogue layer can apply its own
safety checks between the two.  Needle is optional: if it cannot be imported
or loaded, ``plan()`` returns no calls and everything else keeps working.
"""
from __future__ import annotations

import json
import logging
from collections import namedtuple
from functools import partial
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError, validate

from .tools.ros_tools import move_robot
from .tools.testing_tools import blink_led, hello_user

Plan = namedtuple('Plan', 'confidence calls')    # calls: [(name, validated_args)]


class ToolExecutor:
    def __init__(self, move_handler, log=None, use_needle=True):
        self.log = log or logging.getLogger('voice_control.tools')
        schema_path = Path(__file__).resolve().parent / 'tools.json'
        with schema_path.open(encoding='utf-8') as file:
            schemas = json.load(file)
        for schema in schemas:
            Draft202012Validator.check_schema(schema['parameters'])

        self.schemas = {schema['name']: schema for schema in schemas}
        self.handlers = {
            'blink_led': blink_led,
            'move_robot': partial(move_robot, enqueue=move_handler),
            'hello_user': hello_user,
        }
        if set(self.schemas) != set(self.handlers):
            raise ValueError('tools.json and handlers do not match')

        self.agent = None
        if use_needle:
            try:
                import needle
                self.agent = needle.Needle(tools=schemas)
            except Exception as error:
                self.log.warning(f'Needle unavailable, using local rules only: {error}')
        self.log.info(f'Loaded tools: {", ".join(self.schemas)}'
                      f'{" (Needle ready)" if self.agent else ""}')

    @property
    def has_planner(self) -> bool:
        return self.agent is not None

    def plan(self, command: str) -> Plan:
        """Ask Needle which tool(s) the text maps to.  Never executes anything."""
        if self.agent is None:
            return Plan(None, [])
        self.agent.reset()
        response = self.agent.complete(command)
        confidence = response.get('confidence')
        calls = []
        for call in response.get('function_calls', []):
            name, arguments = call.get('name'), call.get('arguments', {}) or {}
            schema = self.schemas.get(name)
            if schema is None:
                self.log.warning(f'Needle proposed unknown tool: {name}')
                continue
            try:
                validate(arguments, schema['parameters'])
            except ValidationError as error:
                self.log.warning(f'Invalid arguments for {name}: {error.message}')
                continue
            calls.append((name, arguments))
        self.log.info(f'Needle confidence: {confidence}; calls: {calls}')
        return Plan(confidence, calls)

    def execute(self, name: str, arguments: dict):
        handler, schema = self.handlers.get(name), self.schemas.get(name)
        if handler is None or schema is None:
            raise ValueError(f'unknown tool {name}')
        validate(arguments, schema['parameters'])
        return handler(**arguments)

    def run_command(self, command: str, min_confidence=0.3):
        """Backward-compatible plan+execute (not used by the voice pipeline)."""
        plan = self.plan(command)
        if plan.confidence is not None and plan.confidence < min_confidence:
            return []
        results = []
        for name, arguments in plan.calls:
            try:
                results.append({'tool': name, 'result': self.execute(name, arguments)})
            except Exception as error:
                self.log.error(f'Tool {name} failed: {error}')
        return results
