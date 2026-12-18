"""Validation of candidate SQL: parse/transpile, safety, schema existence, EXPLAIN."""

from sqlsage.validation.parser import ParsedSQL, SQLParseError, parse_sql
from sqlsage.validation.schema_check import SchemaChecker, check_schema
from sqlsage.validation.validator import DefaultValidator, issue_from_db_error

__all__ = [
    "DefaultValidator",
    "ParsedSQL",
    "SQLParseError",
    "SchemaChecker",
    "check_schema",
    "issue_from_db_error",
    "parse_sql",
]
