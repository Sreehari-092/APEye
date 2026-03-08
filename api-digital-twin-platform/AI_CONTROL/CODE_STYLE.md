# Code Style Guide

All generated code must follow strict engineering practices.

## Python Guidelines

Use:

* type hints
* modular functions
* docstrings
* async operations where appropriate

Follow this structure:

class → services → helpers → utilities

Example:

* service layer handles business logic
* controller layer exposes API endpoints
* data layer handles storage

## Naming Conventions

Classes:
PascalCase

Functions:
snake_case

Constants:
UPPER_CASE

Files:
snake_case

## Architecture Principles

1. Separate logic layers
2. Avoid large monolithic functions
3. Use dependency injection when needed
4. Ensure logging is included
5. Write production-ready code

## Error Handling

Always include:

* clear exception handling
* meaningful error messages
* structured logging

## Documentation

Each module must include:

* module description
* function explanation
* input/output definition